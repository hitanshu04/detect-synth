"""
Detect-Synth — FastAPI WebSocket Server

Real-time synthetic voice detection firewall serving sub-50ms verdicts
over WebSocket connections. This module ties the entire ML pipeline
together: zero-copy ingestion → VAD filtering → RMS normalization →
dual-domain feature extraction → model inference → decision routing →
conditional Grad-CAM → JSON response.

Data Flow (per 500ms audio chunk):
    ┌──────────────────────────────────────────────────────────────┐
    │  WebSocket Binary Frame (8000 bytes = 500ms @ 8kHz int16)   │
    └────────────────────┬─────────────────────────────────────────┘
                         │
                         ▼ np.frombuffer (zero-copy view)
    ┌──────────────────────────────────────────────────────────────┐
    │  RMS Normalize → [-1.0, 1.0] float32                        │
    └────────────────────┬─────────────────────────────────────────┘
                         │
                         ▼ Silero VAD (speech probability)
                         │
              ┌──────────┴──────────┐
              │ speech_prob < 0.5    │ speech_prob ≥ 0.5
              │                     │
              ▼                     ▼
         Skip (silence)    Feature Extraction
                           │
                           ▼ Log-Mel + LFCC → [2, 64, 32]
                           │
                           ▼ DetectSynthNet → score [0.0→1.0]
                           │
                    ┌──────┴──────┐
                    │             │
            score ≥ 0.98    score < 0.98
                    │             │
                    ▼             ▼
            EMERGENCY     DecisionRouter
            (short-circuit)  (smoothed avg)
                    │             │
                    └──────┬──────┘
                           │
                    score ≥ 0.75 ?
                    │             │
                    ▼             ▼
               Grad-CAM      null heatmap
               (backward)
                    │             │
                    └──────┬──────┘
                           │
                           ▼
    ┌──────────────────────────────────────────────────────────────┐
    │  JSON Response → WebSocket Text Frame                       │
    └──────────────────────────────────────────────────────────────┘

Execution Model:
    - FastAPI runs on a single-threaded asyncio event loop
    - All blocking PyTorch operations are offloaded to a thread pool
      via asyncio.to_thread() to keep the event loop responsive
    - Each WebSocket connection maintains its own session state
      (moving average window, chunk counter, VAD model state)

Reference: docs/ARCHITECTURE.md §5 — WebSocket Gateway Protocol
Reference: docs/API_SPEC.md — JSON Response Schema
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import math
import os
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
from fastapi import (
    Depends, FastAPI, File, Header, HTTPException, Request, UploadFile,
    WebSocket, WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.config import Config
from backend.features import TelephonyFeatureFusionEngine
from backend.model import DetectSynthNet, conditional_gradcam, gradcam_cells
from backend.audio import preprocess_chunk, fit_length
from backend.storage import CallHistory

# ─── Logging ──────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("detect-synth-server")


# ═══════════════════════════════════════════════════════════════════
# §1  SERVER STATE (Singleton — initialized at startup)
# ═══════════════════════════════════════════════════════════════════


@dataclass
class ServerState:
    """
    Global server state holding loaded models and shared configuration.

    Initialized ONCE at application startup and shared across all WebSocket
    connections. Models are loaded to the dynamically resolved device and kept
    in memory for the server's lifetime.

    NOT read-only, despite what this docstring claimed until D7.11. Silero VAD
    is a TorchScript RNN carrying internal hidden state, and scoring runs in a
    thread pool via asyncio.to_thread(). Three concurrent connections therefore
    raced inside native code and killed the process — measured, reproducible:
    2 connections fine, 3 -> SIGSEGV/SIGABRT with no Python traceback, while
    MAX_CONNECTIONS advertised 50.

    `inference_lock` serialises the entire scoring path. That costs almost
    nothing here: inference is CPU-bound with torch intra-op parallelism
    already using the cores, so concurrent Python threads were contending, not
    scaling.
    """

    config: Config
    device: torch.device
    model: DetectSynthNet
    feature_engine: TelephonyFeatureFusionEngine
    vad_model: Optional[Any] = None  # Silero VAD or None for fallback
    active_connections: int = 0
    # Guards every use of model / fusion / vad_model / feature_engine.
    inference_lock: threading.Lock = field(default_factory=threading.Lock)
    # Optional multi-model ensemble (D7.5). None = single-model serving, the
    # default and the path every existing threshold was calibrated against.
    fusion: Optional[Any] = None  # FusionEngine when FUSION_ENABLED
    # Completed-call audit trail (D8.4). Disabled when DB_PATH is empty, and
    # every method degrades rather than raising — history must never be able
    # to take down inference.
    history: Optional[CallHistory] = None


# Global server state — populated by lifespan startup
_server_state: Optional[ServerState] = None


# ═══════════════════════════════════════════════════════════════════
# §2  SESSION STATE (Per-Connection)
# ═══════════════════════════════════════════════════════════════════


@dataclass
class SessionState:
    """
    Per-WebSocket-connection state tracking.

    Each connected client gets an isolated SessionState with:
    - Unique session ID for audit logging
    - Moving average window for score smoothing
    - Chunk counter for telemetry
    - Timestamps for timeout enforcement
    """

    session_id: str = field(default_factory=lambda: str(uuid.uuid4())[:12])
    chunk_index: int = 0
    start_time: float = field(default_factory=time.perf_counter)
    last_activity: float = field(default_factory=time.perf_counter)

    # 3-chunk window for median filtering
    score_window: deque = field(
        default_factory=lambda: deque(maxlen=3)
    )

    # Rolling CONTEXT buffer of PREPROCESSED chunks (DECISION.md D6.1).
    # A verdict is still emitted every CHUNK_DURATION_MS, but it is scored over
    # the last MODEL_WINDOW_MS of audio. Measured motivation: chunk-level EER is
    # 22.73% vs 17.00% scoring whole utterances — 5.7 points lost to deciding on
    # 500 ms of evidence. Responsiveness is unchanged; evidence per decision grows.
    #
    # Stores POST-preprocess_chunk audio so each chunk keeps its own loudness
    # normalisation — byte-identical to backend.audio.preprocess_window, which is
    # what training uses. Normalising the whole window instead would depend on
    # audio the live path has not received yet.
    #
    # maxlen is generous (32 s); the actual span used is taken from config at
    # score time, so one buffer serves any MODEL_WINDOW_MS without reallocation.
    context_chunks: deque = field(
        default_factory=lambda: deque(maxlen=64)
    )

    # ── RAW (un-preprocessed) context, for score fusion only (D7.5) ──
    # The buffer above holds audio ALREADY through preprocess_chunk at one
    # sample rate. Fusion members do not share a rate — d42 is 8 kHz, d62 is
    # 16 kHz — and each must run preprocess_chunk itself at its OWN rate, or it
    # is fed a distribution it never trained on. Preprocessing once up front
    # would silently mis-serve every member but one.
    #
    # So the fused path keeps the untouched wire audio in parallel and hands
    # each member raw samples to resample and preprocess for itself, which is
    # exactly what evaluate.py does. Empty and unused when fusion is off.
    raw_context_chunks: deque = field(
        default_factory=lambda: deque(maxlen=64)
    )

    # Consecutive threat counter for persistence hysteresis
    consecutive_threats: int = 0
    # D8.6 — the LONGEST run seen, not just the current one. The file path
    # reports `longest_threat_run` and the live path did not, so a client
    # reading that key got a number from one path and `undefined` from the
    # other. Same failure the D7.10 comment warns about, in the other
    # direction. Diagnostic only; nothing decides on it.
    longest_threat_run: int = 0

    # ── Call-level evidence accumulation (D7.9) ──────────────────────
    # Running sum/count over SPEECH chunks only, so pauses neither dilute the
    # mean nor stall it. Kept as a sum rather than a list: a call has no bounded
    # length, and an unbounded list on a long call is a slow leak.
    call_score_sum: float = 0.0
    call_speech_chunks: int = 0
    # Hysteresis state: the tier currently being counted toward escalation, and
    # the tier actually shown to the user.
    pending_tier: tuple = ("GENUINE", "SECURE")
    pending_tier_count: int = 0
    shown_tier: tuple = ("GENUINE", "SECURE")

    # D7.14 — bounded window over the most recent speech chunks, and the
    # highest window mean seen so far in the call. `maxlen` is set from config
    # at first use so the dataclass default stays import-safe.
    # D7.23 — Grad-CAM candidates for THIS call, and the render cache.
    # The live path kept the old per-chunk gate (raw >= GRADCAM_THRESHOLD =
    # 0.75) long after D7.18 moved the file path onto the call verdict, so the
    # two paths explained the same audio by different rules — the identical
    # divergence D7.10 exists to prevent. Measured on a real session: the call
    # reached SYNTHETIC at chunk 48 and produced no heatmap at all, because a
    # FUSED score essentially never reaches a SINGLE-MODEL 0.75.
    #
    # Rendering is cached on the top candidate's chunk index: a backward pass
    # per chunk for an unchanged answer is pure waste, and the top candidate
    # only moves when a more incriminating chunk actually arrives.
    # D8.4 — per-chunk scores held in memory and written ONCE when the call
    # ends. A disk write inside the 500 ms real-time loop would spend latency
    # budget on bookkeeping; a call is reviewed after it finishes, not during.
    # Bounded so an hour-long session cannot grow without limit.
    recorded_chunks: list = field(default_factory=list)
    gradcam_candidates: list = field(default_factory=list)
    gradcam_rendered: list = field(default_factory=list)
    gradcam_key: int = -1
    call_window: deque = field(default_factory=lambda: deque(maxlen=30))
    call_window_max: float = 0.0
    # D7.15 — CAPTURE QUALITY, not a decision input.
    #
    # A weak acoustic capture and a genuine caller look identical in the final
    # score, and neither the operator nor the demo presenter can tell which
    # they are looking at. Measured on three Sarvam runs of the same clip:
    #
    #     run           chunk mean   % chunks >0.5   peak
    #     good              0.4203          40.0%    0.82
    #     degraded          0.2818          12.3%    0.78
    #     failed            0.2202           5.0%    0.67
    #     (genuine voice)   0.2435          14.0%    0.68
    #
    # The failed run carried LESS evidence than real human speech — the
    # artifacts never reached the server. That is diagnosable in the first few
    # seconds from the peak alone, instead of after 40 s of a wasted take.
    call_peak_score: float = 0.0
    call_strong_chunks: int = 0

    def observe_speech_score(self, score: float, config: Config) -> None:
        """Record one SPEECH chunk into both call statistics.

        Called only for chunks that pass VAD, so pauses neither dilute nor
        stall the call statistic.
        """
        self.call_score_sum += score
        self.call_speech_chunks += 1

        # Diagnostics only — never fed to classify_call_verdict. A capture
        # meter that could move the verdict would be a second, unvalidated
        # decision path (D7.15).
        if score > self.call_peak_score:
            self.call_peak_score = score
        if score > 0.5:
            self.call_strong_chunks += 1

        if self.call_window.maxlen != config.CALL_WINDOW_CHUNKS:
            self.call_window = deque(self.call_window,
                                     maxlen=config.CALL_WINDOW_CHUNKS)
        self.call_window.append(score)
        if len(self.call_window) == self.call_window.maxlen:
            w = sum(self.call_window) / len(self.call_window)
            if w > self.call_window_max:
                self.call_window_max = w

    def call_mean_score(self, config: Optional[Config] = None) -> float:
        """The statistic the verdict rests on.

        WHY THERE ARE TWO, AND WHY THE DEFAULT CHANGED (D7.14).

        `cumulative_mean` averages EVERY speech chunk since the call began. It
        is unbounded, so it keeps absorbing new chunks and drifts for as long
        as the call runs — the verdict becomes a function of how long you
        listened. Measured on one Sarvam clip through the live mic:

            24 s of audio -> 0.4203  -> flagged
            57 s of audio -> 0.2818  -> missed

        Same source, same setup, opposite verdict. The running mean fell
        monotonically from 0.776 to 0.282 as ordinary later speech averaged
        away strong early evidence, crossed back under the threshold at chunk
        101, and de-escalation is immediate — so a correctly-flagged call
        silently un-flagged itself after 50 seconds.

        `window_max_mean` takes the mean over the last CALL_WINDOW_CHUNKS
        speech chunks and keeps the HIGHEST such window seen. This is a
        correctness fix, not a tuning choice:

          - duration-independent: a bounded window cannot drift with call
            length, so the same audio gives the same answer at 24 s and 57 s;
          - monotone in evidence: more listening can only raise the maximum,
            so "flagged, then silently un-flagged" is unreachable;
          - it asks the question a firewall actually asks — was ANY sustained
            stretch of this call synthetic — rather than whether the average
            of the entire call was.

        The cost is that the maximum never decays, so one sustained noisy
        stretch on a genuine call latches. The escalation hysteresis still
        applies, and CALL_STATISTIC=cumulative_mean restores the old behaviour
        exactly for A/B comparison.
        """
        stat = getattr(config, "CALL_STATISTIC", "cumulative_mean") if config \
            else "cumulative_mean"
        if stat == "window_max_mean":
            return self.call_window_max
        if self.call_speech_chunks == 0:
            return 0.0
        return self.call_score_sum / self.call_speech_chunks

    def smoothed_score(self) -> float:
        """
        Compute the median score over the last 3 chunks.
        Median filtering eliminates single-chunk consonant noise spikes
        (e.g., 'S', 'T', 'K' friction sounds) during human speech while
        maintaining 100% threat detection for sustained AI voice attacks.
        """
        if not self.score_window:
            return 0.0
        import statistics
        return float(statistics.median(self.score_window))


# ═══════════════════════════════════════════════════════════════════
# §3  DECISION ROUTER
# ═══════════════════════════════════════════════════════════════════


def classify_call_verdict(
    call_mean: float,
    session: "SessionState",
    config: Config,
) -> tuple[str, str]:
    """Verdict from CALL-LEVEL evidence, not the last 1.5 s (D7.9).

    WHY THIS REPLACES THE SPIKE-DRIVEN LADDER. Every accuracy figure in this
    project aggregates a whole utterance by MEAN. The product did not — it drove
    the verdict from a median-of-3 chunk window, which reacts to instantaneous
    spikes. Measured end-to-end on 60-chunk calls: genuine callers average
    0.113-0.169 but SPIKE to 0.774, so the ladder fired SUSPICIOUS and even
    EMERGENCY on real humans whose mean was nowhere near a threat. Evaluation
    and product were measuring different things, and only evaluation was checked.

    TWO GUARDS, BOTH MEASURED RATHER THAN CHOSEN.

    1. MINIMUM EVIDENCE. The running mean starts noisy and biased by whichever
       chunks arrive first, then decays. Across 20 genuine calls the worst
       running mean is 0.234 at 10 speech chunks and only settles to 0.170 by
       30. Committing at 10 flagged a real caller whose FINAL mean was a safe
       0.169. Below the minimum this returns GENUINE — a false EMERGENCY in the
       first seconds of a live call is unrecoverable, and the score is least
       trustworthy exactly there.

    2. ESCALATION HYSTERESIS. A tier must HOLD for CALL_ESCALATE_CONSECUTIVE
       chunks before it is shown, so a mean wandering across a threshold cannot
       make the UI flash an accusation and then take it back. DE-ESCALATION IS
       IMMEDIATE AND DELIBERATELY ASYMMETRIC: clearing a caller is never the
       dangerous direction, and making a real human wait to be un-flagged is the
       worse experience. It costs nothing in detection either — a real deepfake
       sits above its threshold continuously and clears the hold at once.

    Mutates `session`'s hysteresis counters, which is why it takes the session
    rather than plain values.
    """
    if session.call_speech_chunks < config.CALL_MIN_SPEECH_CHUNKS:
        # D7.19 — below the evidence minimum this used to return GENUINE, i.e.
        # it rendered "I do not know yet" as "this caller is safe". Measured
        # cost: three Sarvam deepfakes whose speech chunks fell just under the
        # minimum (25/22/16) reported verdict GENUINE with mean 0.0000 while
        # their MEDIAN chunk score was 0.54-0.62 and peak 0.82 — the model was
        # certain and the product said clear. A security system must fail
        # closed on missing evidence: UNKNOWN is not CLEAN.
        # D8.6 — and record it ON THE SESSION, not only in the return value.
        # `shown_tier` is what teardown persists (§9), and it is initialised to
        # ("GENUINE", "SECURE") and assigned ONLY in the ladder below — which
        # this branch returns before ever reaching. So a call that never met
        # the evidence minimum sent INSUFFICIENT_EVIDENCE correctly on every
        # chunk and then stored GENUINE. Measured on three Sarvam deepfakes
        # (16/22/25 speech chunks): the wire said INSUFFICIENT_EVIDENCE, the
        # audit trail said GENUINE. D7.19's fail-open, one layer down — and
        # worse there, because the stored record is the one produced as
        # evidence later.
        session.shown_tier = ("INSUFFICIENT_EVIDENCE", "PENDING")
        return session.shown_tier

    if call_mean >= config.CALL_EMERGENCY_THRESHOLD:
        tier = ("EMERGENCY", "CRITICAL")
    elif call_mean >= config.CALL_SYNTHETIC_THRESHOLD:
        tier = ("SYNTHETIC", "HIGH")
    elif call_mean >= config.CALL_SUSPICIOUS_THRESHOLD:
        tier = ("SUSPICIOUS", "ELEVATED")
    else:
        tier = ("GENUINE", "SECURE")

    if tier[0] == session.pending_tier[0]:
        session.pending_tier_count += 1
    else:
        session.pending_tier, session.pending_tier_count = tier, 1

    rank = {"GENUINE": 0, "SUSPICIOUS": 1, "SYNTHETIC": 2, "EMERGENCY": 3}
    # INSUFFICIENT_EVIDENCE is not a tier on this ladder — it is the absence of
    # one — so it is not a key here. It ranks as 0 so that the first tier
    # computed once evidence arrives replaces it immediately rather than having
    # to out-rank a missing entry. speech_chunks is monotonic, so this branch
    # is never re-entered after the minimum is met and a real tier cannot be
    # clobbered by it.
    if (rank[tier[0]] <= rank.get(session.shown_tier[0], 0)
            or session.pending_tier_count >= config.CALL_ESCALATE_CONSECUTIVE):
        session.shown_tier = tier
    return session.shown_tier


def classify_verdict(
    raw_score: float,
    smoothed_score: float,
    consecutive_threats: int,
    config: Config,
) -> tuple[str, str]:
    """
    Route the smoothed detection score to a verdict and alert level.

    Thresholds are read from `config` (SSOT) — NOT hardcoded — so the numbers
    the server reports to clients are exactly the numbers it applies. See
    DECISION.md D1.2. The ladder is evaluated top-down on the smoothed score:

        smoothed ≥ EMERGENCY_THRESHOLD  & consec ≥ EMERGENCY_CONSECUTIVE → EMERGENCY
        smoothed ≥ SYNTHETIC_THRESHOLD  & consec ≥ SYNTHETIC_CONSECUTIVE → SYNTHETIC
        smoothed ≥ SUSPICIOUS_THRESHOLD & raw ≥ SUSPICIOUS_RAW_THRESHOLD  → SUSPICIOUS
        else                                                             → GENUINE
    """
    if (
        smoothed_score >= config.EMERGENCY_THRESHOLD
        and consecutive_threats >= config.EMERGENCY_CONSECUTIVE
    ):
        return "EMERGENCY", "EMERGENCY"
    elif (
        smoothed_score >= config.SYNTHETIC_THRESHOLD
        and consecutive_threats >= config.SYNTHETIC_CONSECUTIVE
    ):
        return "SYNTHETIC", "CRITICAL"
    elif (
        smoothed_score >= config.SUSPICIOUS_THRESHOLD
        and raw_score >= config.SUSPICIOUS_RAW_THRESHOLD
    ):
        return "SUSPICIOUS", "ELEVATED"
    else:
        return "GENUINE", "SECURE"


# ═══════════════════════════════════════════════════════════════════
# §4  AUDIO PROCESSING UTILITIES
# ═══════════════════════════════════════════════════════════════════
#
# The canonical audio transforms — rms_normalize, pre_emphasis, and the
# shared preprocess_chunk() — now live in backend/audio.py (single source of
# truth, imported above) so training and both serving paths use byte-identical
# preprocessing. See DECISION.md D1.1 and FLOW.md §4. Only frame validation and
# the fallback VAD (server-specific concerns) remain here.


def validate_frame(
    frame_bytes: bytes,
    config: Config,
) -> Optional[str]:
    """
    Validate incoming WebSocket binary frame.

    Returns None if valid, or an error message string if invalid.
    """
    n_bytes = len(frame_bytes)
    if n_bytes < config.MIN_FRAME_BYTES:
        return f"Frame too short: {n_bytes} bytes (min: {config.MIN_FRAME_BYTES})"
    if n_bytes > config.MAX_FRAME_BYTES:
        return f"Frame too long: {n_bytes} bytes (max: {config.MAX_FRAME_BYTES})"
    if n_bytes % 2 != 0:
        return f"Frame has odd byte count ({n_bytes}). Expected int16 PCM (2 bytes/sample)."
    return None


def energy_vad_fallback(audio: torch.Tensor, threshold: float = 0.01) -> float:
    """
    Simple energy-based Voice Activity Detection fallback.

    Used when Silero VAD is unavailable (no internet for torch.hub,
    or incompatible environment). Less accurate than Silero but
    functional for basic speech/silence discrimination.

    Args:
        audio:     1D float32 audio tensor, normalized to [-1, 1].
        threshold: RMS energy threshold for speech detection.

    Returns:
        Speech probability estimate in [0.0, 1.0].
    """
    energy = torch.sqrt(torch.mean(audio ** 2)).item()
    return min(energy / threshold, 1.0)


def speech_probability(
    audio_tensor: torch.Tensor,
    vad_model,
    config: Config,
    device: torch.device,
) -> float:
    """Mean speech probability for one RAW chunk. SSOT for both serving paths.

    MUST be called on raw audio, before preprocess_chunk: preprocessing
    rms-normalizes, which amplifies an ambient noise floor to target_rms and
    fools the VAD into calling silence "speech".

    Extracted in D7.10 because the file path had no VAD at all while the live
    path gated on one. The call-level mean only averages SPEECH chunks, so a
    file whose silence was counted produced a different mean — and therefore a
    different verdict — than the identical audio streamed live.
    """
    if vad_model is not None:
        try:
            # Silero carries RNN hidden state ACROSS calls. One instance is
            # shared by every session, so without a reset, session B's speech
            # probability depends on whatever session A last said — and the
            # file path's results depend on chunk interleaving. Resetting makes
            # each 500 ms chunk independent, which is how the score is used
            # anyway (mean over fixed sub-windows) and is what makes the live
            # and file paths reproduce each other (D7.10/D7.11).
            if hasattr(vad_model, "reset_states"):
                vad_model.reset_states()
            # Silero needs fixed slices: 256 samples @ 8 kHz, 512 @ 16 kHz.
            vad_input = audio_tensor.cpu() if device.type != "cpu" else audio_tensor
            window_size = 256 if config.SAMPLE_RATE == 8000 else 512
            n_samples = vad_input.shape[0]
            probs = [
                vad_model(vad_input[i : i + window_size], config.SAMPLE_RATE).item()
                for i in range(0, n_samples - window_size + 1, window_size)
            ]
            return (sum(probs) / len(probs)) if probs else 0.0
        except Exception:
            return energy_vad_fallback(audio_tensor)
    return energy_vad_fallback(audio_tensor)


# ═══════════════════════════════════════════════════════════════════
# §5  SYNCHRONOUS PROCESSING PIPELINE
# ═══════════════════════════════════════════════════════════════════


def process_chunk_sync(
    frame_bytes: bytes,
    session: SessionState,
    state: ServerState,
) -> dict:
    """
    Process a single 500ms audio chunk through the full pipeline.

    This function runs in a THREAD POOL (via asyncio.to_thread) to
    avoid blocking the asyncio event loop. All PyTorch operations
    happen within this function.

    Pipeline:
        1. Zero-copy bytes → numpy → torch conversion
        2. RMS normalization
        3. VAD check (skip non-speech)
        4. Feature extraction (Log-Mel + LFCC → [2, 64, 32])
        5. Model inference (DetectSynthNet → score)
        6. Decision routing (smoothed verdict)
        7. Conditional Grad-CAM (if score ≥ 0.75)
        8. JSON response construction

    Args:
        frame_bytes: Raw int16 PCM audio bytes from WebSocket.
        session:     Per-connection session state.
        state:       Global server state with loaded models.

    Returns:
        Dictionary conforming to the API response schema.
    """
    t_start = time.perf_counter()

    config = state.config
    device = state.device

    # ─── Step 1: Zero-Copy Bytes → Tensor ─────────────────────────
    # np.frombuffer creates a READ-ONLY view (zero copy from bytes).
    # .copy() creates ONE writable copy for PyTorch compatibility.
    raw_np = np.frombuffer(frame_bytes, dtype=np.int16).copy()
    audio_tensor = (
        torch.from_numpy(raw_np)
        .to(device)
        .float()
        / 32768.0  # int16 → [-1.0, 1.0] float32
    )

    # Fit to exactly CHUNK_SAMPLES so VAD windowing and the feature grid are
    # deterministic. (preprocess_chunk re-fits too; the second fit is a no-op.)
    audio_tensor = fit_length(audio_tensor, config.CHUNK_SAMPLES)

    # ─── Step 2: Voice Activity Detection (on RAW audio) ──────────
    # IMPORTANT: VAD must run BEFORE preprocess_chunk. preprocess_chunk
    # rms-normalizes, which would amplify an ambient noise floor up to
    # target_rms and fool the VAD into calling silence "speech". VAD is a
    # serve-side GATE (decides whether to score) — it does not transform the
    # audio the model sees, so it lives here, not in the shared chain.
    # Mean speech probability across the 500 ms chunk. Sustained human speech
    # sits high (>0.30); transient noise (finger snaps, horns, clicks) sits low
    # (<0.15). Shared with the file path — see speech_probability (D7.10).
    speech_prob = speech_probability(audio_tensor, state.vad_model, config, device)

    # Gate on the CONFIG VAD threshold (SSOT). Filters transient clicks/snaps
    # while admitting sustained speech. Previously hardcoded 0.35. See D1.2.
    is_speech = speech_prob >= config.VAD_THRESHOLD

    # ─── Step 3: Canonical preprocessing (shared with file + train) ───
    # preprocess_chunk() is the SINGLE deterministic transform used by every
    # code path (backend/audio.py): [bandpass?] → μ-law → rms → pre-emphasis
    # → fit → clamp. Running it here (and only here) guarantees the live path
    # feeds the model the exact same distribution training produced.
    if is_speech:
        # Keep the RAW chunk before preprocessing — fusion members each need to
        # resample and preprocess at their own rate (D7.5). Only when fusion is
        # active, so the default path allocates nothing extra.
        if state.fusion is not None:
            session.raw_context_chunks.append(audio_tensor.clone())
        audio_tensor = preprocess_chunk(audio_tensor, config)

    # ─── Step 4-6: Classification (only if speech detected) ───────
    raw_score = 0.0
    gradcam_base64 = None

    if is_speech:
        # ─── Rolling context assembly (D6.1) ──────────────────────
        # Append this preprocessed chunk, then score over the last
        # MODEL_WINDOW_SAMPLES. Only SPEECH chunks enter the buffer, so a pause
        # does not flush the context with silence and dilute the evidence.
        session.context_chunks.append(audio_tensor)

        n_needed = max(1, config.MODEL_WINDOW_SAMPLES // config.CHUNK_SAMPLES)
        recent = list(session.context_chunks)[-n_needed:]
        window = torch.cat(recent) if len(recent) > 1 else recent[0]

        # Early in a call the buffer is short. REPEAT-pad, matching exactly what
        # backend.audio.preprocess_window does at training time (D6.1).
        # Zero-padding here would feed the model a silence/speech ratio it never
        # saw in training — and a zero-padded 4 s smoke run scored 82% EER,
        # worse than chance.
        if window.shape[-1] < config.MODEL_WINDOW_SAMPLES:
            reps = -(-config.MODEL_WINDOW_SAMPLES // window.shape[-1])
            window = window.repeat(reps)[: config.MODEL_WINDOW_SAMPLES]

        # Step 4: Feature extraction
        with torch.no_grad():
            features = state.feature_engine(window)   # [2, FREQ, TIME]
            features = features.unsqueeze(0)          # add batch dim

            # Step 5: Model inference (Native FP32 Probability)
            score_tensor = state.model(features)  # [1, 1]
            raw_score = score_tensor.item()

            # ─── Step 5b: Score fusion, if enabled (D7.5) ─────────────
            # Measured 24.90% -> 20.26% EER on unseen attacks, because d42 and
            # d62 fail on DISJOINT attack sets. Each member resamples and
            # preprocesses the RAW window for itself, so both see the exact
            # distribution they were trained and evaluated on.
            #
            # The single-model score above is still computed: it drives Grad-CAM
            # (which needs one concrete model to attribute to) and gives
            # /health a baseline to compare against. Only `raw_score` changes.
            if state.fusion is not None and session.raw_context_chunks:
                raw_recent = list(session.raw_context_chunks)[-n_needed:]
                raw_window = (
                    torch.cat(raw_recent) if len(raw_recent) > 1 else raw_recent[0]
                )
                if raw_window.shape[-1] < config.MODEL_WINDOW_SAMPLES:
                    reps = -(-config.MODEL_WINDOW_SAMPLES // raw_window.shape[-1])
                    raw_window = raw_window.repeat(reps)[: config.MODEL_WINDOW_SAMPLES]
                wire_rate = config.WIRE_SAMPLE_RATE or config.SAMPLE_RATE
                raw_score, member_scores = state.fusion.score(raw_window, wire_rate)
                logger.debug(f"fusion members={member_scores} fused={raw_score:.4f}")

        # Update moving average window
        session.score_window.append(raw_score)

        # Step 7: retain this chunk as Grad-CAM evidence (D7.23). Rendering
        # waits for the call verdict below — see gradcam_for_call().
        if is_speech:
            session.gradcam_candidates.append(
                (raw_score, session.chunk_index + 1, features.detach())
            )
            session.gradcam_candidates.sort(key=lambda c: -c[0])
            del session.gradcam_candidates[config.GRADCAM_TOP_K :]

    # ─── Step 6: Decision Routing (Persistence Hysteresis) ────────
    # A frame counts as a "threat" when raw ≥ THREAT_INCREMENT_THRESHOLD (config
    # SSOT). This drives the consecutive-threat hysteresis classify_verdict uses.
    if raw_score >= config.THREAT_INCREMENT_THRESHOLD:
        session.consecutive_threats += 1
        session.longest_threat_run = max(
            session.longest_threat_run, session.consecutive_threats
        )
    else:
        session.consecutive_threats = 0

    smoothed = session.smoothed_score()

    # ─── Call-level evidence accumulation (D7.9) ──────────────────
    # A verdict about a CALL should rest on the whole call, not on the last
    # 1.5 s. Measured end-to-end: genuine callers average 0.113-0.169 over a
    # 60-chunk call but spike to 0.774, and a spike-driven ladder fired
    # SUSPICIOUS/EMERGENCY on real humans while their mean was nowhere near a
    # threat. The mean separates cleanly; the spike does not.
    #
    # Only SPEECH chunks accumulate, so pauses neither dilute nor stall it.
    if is_speech:
        session.observe_speech_score(raw_score, config)

    call_mean = session.call_mean_score(config)
    use_call = (
        config.CALL_MEAN_ENABLED
        and session.call_speech_chunks >= config.CALL_MIN_SPEECH_CHUNKS
    )

    if config.CALL_MEAN_ENABLED:
        verdict, alert_level = classify_call_verdict(call_mean, session, config)
    else:
        verdict, alert_level = classify_verdict(
            raw_score, smoothed, session.consecutive_threats, config
        )

    # ─── Grad-CAM for the CALL, once the call has a verdict (D7.23) ──
    # Same rule as the file path: explain a decision that was made, never a
    # chunk that happened to spike. Re-rendered only when the most
    # incriminating chunk changes; cached otherwise, so a flagged call does
    # not pay a backward pass every 500 ms for the same picture.
    if verdict not in ("GENUINE", "INSUFFICIENT_EVIDENCE") and session.gradcam_candidates:
        top_key = session.gradcam_candidates[0][1]
        if session.gradcam_key != top_key:
            session.gradcam_rendered = gradcam_for_call(
                verdict, session.gradcam_candidates, state.model, config
            )
            session.gradcam_key = top_key
    elif verdict in ("GENUINE", "INSUFFICIENT_EVIDENCE"):
        # De-escalated (or never escalated): the explanation must go with the
        # verdict it explained, or the screen keeps accusing after the engine
        # has stopped.
        session.gradcam_rendered = []
        session.gradcam_key = -1
    gradcam_regions = session.gradcam_rendered
    if gradcam_regions:
        gradcam_base64 = gradcam_regions[0]["heatmap_base64"]

    # D8.4 — accumulate for the end-of-call commit. Bounded at 7200 frames
    # (one hour at 500 ms, matching MAX_SESSION_SEC) so a forgotten tab cannot
    # grow this without limit.
    if len(session.recorded_chunks) < 7200:
        session.recorded_chunks.append(
            (session.chunk_index + 1, raw_score, is_speech)
        )

    # Update session state
    session.chunk_index += 1
    session.last_activity = time.perf_counter()

    # ─── Step 8: JSON Response ────────────────────────────────────
    processing_ms = (time.perf_counter() - t_start) * 1000

    response = {
        "version": "1.0",
        "session_id": session.session_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "chunk_index": session.chunk_index,
        "processing_time_ms": round(processing_ms, 2),
        "vad": {
            "is_speech": is_speech,
            "speech_probability": round(speech_prob, 4),
        },
        # What the verdict actually rests on (D7.9). The UI can show the live
        # per-chunk score on a timeline while the VERDICT tracks the call mean,
        # and `evidence_ready` tells it when the system has enough audio to
        # commit — so a demo can display "listening…" instead of a premature
        # GENUINE that later flips.
        "call_evidence": {
            "mean_score": round(call_mean, 6),
            "speech_chunks": session.call_speech_chunks,
            "chunks_required": config.CALL_MIN_SPEECH_CHUNKS,
            "evidence_ready": bool(use_call),
            "driven_by": "call_mean" if use_call else "insufficient_evidence",
            # D7.14 — THE SECOND HOLD, which was invisible.
            #
            # Clearing CALL_MIN_SPEECH_CHUNKS is not enough to show a verdict:
            # the tier must then hold for CALL_ESCALATE_CONSECUTIVE chunks
            # (D7.9 hysteresis). So the true minimum call is 30 speech chunks
            # PLUS 5 more, and a call that stops in between displays GENUINE
            # while the engine has already decided otherwise.
            #
            # Measured: a Sarvam call reached its 30th speech chunk at position
            # 38 of 41, leaving 3 chunks against the 5 required. Call mean was
            # 0.4202 — above SYNTHETIC — and the screen said GENUINE. It was
            # short by 2 chunks, exactly one second, with nothing on screen
            # indicating a second hold existed at all.
            "pending_tier": session.pending_tier[0],
            "escalation_progress": session.pending_tier_count,
            "escalation_required": config.CALL_ESCALATE_CONSECUTIVE,
            # D7.16 — PROVISIONAL reading while the window fills.
            # window_max_mean is 0.0 until it has CALL_WINDOW_CHUNKS speech
            # chunks, and the gauge rendered that literally. A meter reading
            # 0.00 asserts "no threat"; the truth was "not measured yet", and
            # those are opposite claims. The cumulative mean is a defensible
            # provisional value — it is what the old statistic used — and the
            # client shows it dimmed and labelled until evidence_ready.
            "provisional_score": round(
                session.call_score_sum / session.call_speech_chunks, 6
            ) if session.call_speech_chunks else 0.0,
            # D7.15 — capture diagnostics. Reported, never used to decide.
            "peak_score": round(session.call_peak_score, 4),
            "strong_chunks": session.call_strong_chunks,
            "strong_fraction": round(
                session.call_strong_chunks / session.call_speech_chunks, 4
            ) if session.call_speech_chunks else 0.0,
            "longest_threat_run": session.longest_threat_run,
        },
        "classification": {
            "verdict": verdict,
            "raw_score": round(raw_score, 6),
            "smoothed_score": round(smoothed, 6),
            "is_smoothed": len(session.score_window) > 1,
            "alert_level": alert_level,
            "threshold_config": {
                "emergency": config.EMERGENCY_THRESHOLD,
                "synthetic": config.SYNTHETIC_THRESHOLD,
                "gradcam": config.GRADCAM_THRESHOLD,
            },
        },
        "explainability": {
            "gradcam_triggered": gradcam_base64 is not None,
            "gradcam_base64": gradcam_base64,
            # Same contract as /api/v1/analyze (D7.10 parity is about the
            # SHAPE, not only the verdict), so one client renders both paths.
            "gradcam_regions": gradcam_regions,
        },
        "device_info": {
            "compute_device": str(device),
            "model_precision": config.MODEL_PRECISION,
        },
    }

    return response


def process_chunk_locked(
    frame_bytes: bytes,
    session: SessionState,
    state: ServerState,
) -> dict:
    """process_chunk_sync serialised on the shared inference lock (D7.11).

    Every WebSocket session runs process_chunk_sync in a thread pool, and every
    session shares one model, one FusionEngine, one feature engine and one
    Silero VAD — the last of which is a TorchScript RNN mutating hidden state on
    each call. Measured on this machine: 2 concurrent connections fine, 3 kills
    the process with SIGSEGV/SIGABRT and no Python traceback, while
    MAX_CONNECTIONS advertised 50.

    Serialising costs essentially nothing: inference is CPU-bound and torch
    already parallelises within an op, so the threads were contending for the
    same cores rather than adding throughput. Correctness first — a firewall
    that segfaults when a second caller dials in is not a firewall.
    """
    with state.inference_lock:
        return process_chunk_sync(frame_bytes, session, state)


# ═══════════════════════════════════════════════════════════════════
# §6  MODEL LOADING
# ═══════════════════════════════════════════════════════════════════


def load_vad_model() -> Optional[Any]:
    """
    Load Silero VAD model via torch.hub.

    Silero VAD is a lightweight LSTM-based voice activity detector
    (<1MB) that runs in <5ms per chunk. It filters silence frames
    BEFORE the heavier feature extraction + model inference pipeline,
    saving ~80% of compute on typical calls with pauses.

    Falls back to energy-based VAD if torch.hub is unavailable
    (e.g., no internet, firewall, CI/CD environments).

    Returns:
        Silero VAD model, or None if unavailable.
    """
    try:
        model, _ = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            force_reload=False,
            trust_repo=True,
        )
        model.eval()
        logger.info("Silero VAD loaded successfully from torch.hub")
        return model
    except Exception as e:
        logger.warning(
            f"Silero VAD unavailable ({type(e).__name__}: {e}). "
            f"Using energy-based VAD fallback."
        )
        return None


def _check_feature_compatibility(checkpoint_path: Path, config: Config) -> dict:
    """Compare a checkpoint's recorded feature config against the running one.

    See DECISION.md D5.4. Mismatching a checkpoint with the feature distribution
    it was trained on does NOT raise — the model simply returns near-constant
    confident scores for every input (measured: class medians 0.9930 vs 0.9920,
    chunk EER 54.55%). Detecting that at load time is the difference between a
    five-second fix and debugging the wrong subsystem.

    We LOG LOUDLY rather than refuse to start. A hard failure would take a live
    firewall offline over a metadata file, which is a worse outcome than a
    degraded one that is clearly announced — so the state is also surfaced on
    /health for monitoring to catch.
    """
    expected = config.feature_fingerprint()
    meta_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".meta.json")

    if not meta_path.exists():
        logger.warning(
            f"No feature-config sidecar beside {checkpoint_path.name}. Cannot "
            f"verify the checkpoint matches the running feature configuration "
            f"(fingerprint {expected}). Checkpoints trained before D5.4 have no "
            f"sidecar; if scores look uniformly confident regardless of input, "
            f"this is the first thing to check."
        )
        return {"verified": False, "reason": "no_sidecar", "expected": expected}

    try:
        meta = json.loads(meta_path.read_text())
    except Exception as e:
        logger.warning(f"Unreadable sidecar {meta_path.name}: {e}")
        return {"verified": False, "reason": "unreadable_sidecar", "expected": expected}

    found = meta.get("fingerprint")
    if found == expected:
        logger.info(f"Feature config verified (fingerprint {expected}).")
        return {"verified": True, "fingerprint": expected}

    logger.error(
        "=" * 70 + "\n"
        f"FEATURE CONFIG MISMATCH — predictions will be UNRELIABLE.\n"
        f"  checkpoint was trained with : {found}\n"
        f"  server is running with      : {expected}\n"
        f"  checkpoint feature settings : {meta.get('feature_config', {})}\n"
        f"A model fed a distribution it was not trained on does not error — it\n"
        f"returns confident, near-constant scores for every input. Either load a\n"
        f"checkpoint trained with this configuration, or set the feature settings\n"
        f"back to match (e.g. APPLY_FEATURE_NORM). See DECISION.md D5.4.\n"
        + "=" * 70
    )
    return {"verified": False, "reason": "mismatch",
            "expected": expected, "found": found}


def load_model(config: Config) -> DetectSynthNet:
    """
    Load the DetectSynthNet model, with or without quantized weights.

    Loading strategy:
        1. If checkpoint exists → load state dict
        2. If no checkpoint → initialize with random weights
           (suitable for dry-run testing and development)

    Args:
        config: Configuration with model path and device settings.

    Returns:
        Loaded model in eval mode on the target device.
    """
    model = DetectSynthNet(config)
    checkpoint_path = Path(config.MODEL_CHECKPOINT_PATH)

    # Default state: no weights loaded at all. Random weights are the most
    # dangerous case of the three (the server looks healthy and is pure noise),
    # so it is reported as unverified rather than silently ignored.
    checkpoint_status: dict = {
        "verified": False,
        "reason": "no_checkpoint",
        "expected": config.feature_fingerprint(),
    }

    if checkpoint_path.exists():
        try:
            # Attempt to load quantized or regular state dict
            state_dict = torch.load(
                checkpoint_path,
                map_location=config.DEVICE,
                weights_only=True,
            )
            # strict=False tolerates EXTRA keys (forward compatibility with a
            # checkpoint that carries more than this build needs). It also
            # tolerates MISSING keys, which is the dangerous half: those layers
            # silently keep their random initialisation and the server serves a
            # partly-untrained model while logging nothing. `evaluate.py` uses
            # strict=True, so the lenient path was the *serving* one — backwards.
            # Keep the tolerance, but never let a missing key pass unannounced.
            incompat = model.load_state_dict(state_dict, strict=False)
            logger.info(f"Model loaded from: {checkpoint_path}")

            if incompat.missing_keys:
                logger.error(
                    f"{len(incompat.missing_keys)} parameter tensors were NOT in "
                    f"the checkpoint and remain RANDOMLY INITIALISED — predictions "
                    f"will be unreliable. Missing (first 5): "
                    f"{incompat.missing_keys[:5]}"
                )
            if incompat.unexpected_keys:
                logger.warning(
                    f"{len(incompat.unexpected_keys)} unexpected keys in the "
                    f"checkpoint were ignored (first 5): "
                    f"{incompat.unexpected_keys[:5]}"
                )

            checkpoint_status = _check_feature_compatibility(checkpoint_path, config)
            checkpoint_status["missing_keys"] = len(incompat.missing_keys)
            checkpoint_status["unexpected_keys"] = len(incompat.unexpected_keys)
            if incompat.missing_keys:
                # A partially-loaded model must never report itself verified.
                checkpoint_status["verified"] = False
                checkpoint_status["reason"] = "missing_parameters"
        except Exception as e:
            logger.warning(
                f"Could not load checkpoint ({type(e).__name__}: {e}). "
                f"Using randomly initialized weights."
            )
            checkpoint_status = {
                "verified": False,
                "reason": "load_failed",
                "expected": config.feature_fingerprint(),
            }
    else:
        logger.warning(
            f"No checkpoint found at {checkpoint_path}. "
            f"Using randomly initialized weights. "
            f"Run 'python -m backend.train --dry-run' to generate weights."
        )

    # Attached to the model (not ServerState) so every caller that builds a model
    # — server, tests, verify_engine — carries the provenance with it.
    model.checkpoint_status = checkpoint_status

    model = model.to(config.DEVICE).eval()

    # ─── FP32 NATIVE EXECUTION ────────────────────────────────────────
    # We must run in FP32. Dynamic INT8 quantization destroys the precision 
    # of the TCN features and breaks the torch.backward() pass required 
    # for Grad-CAM generation.

    # Log parameter count
    param_count = model.count_parameters()
    logger.info(f"Model parameters: {param_count:,}")
    logger.info(f"Model device: {config.DEVICE}")

    return model


# ═══════════════════════════════════════════════════════════════════
# §7  FASTAPI APPLICATION
# ═══════════════════════════════════════════════════════════════════


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager — handles startup and shutdown.

    Startup:
        1. Initialize Config (resolves hardware device)
        2. Load DetectSynthNet model + weights
        3. Initialize TelephonyFeatureFusionEngine
        4. Load Silero VAD model (with fallback)
        5. Set global server state

    Shutdown:
        1. Log shutdown message
        2. Release model references (GC handles the rest)
    """
    global _server_state

    logger.info("=" * 65)
    logger.info("  DETECT-SYNTH SERVER STARTING")
    logger.info("=" * 65)

    # Build config from environment / .env (SSOT). Falls back to dataclass
    # defaults when no env/.env is present, so this is a no-op in dev. See D1.2.
    config = Config.from_env()
    device = config.DEVICE

    logger.info(f"Device resolved: {device}")

    # Load models
    vad_model = load_vad_model()

    # ─── Optional score fusion (D7.5) ────────────────────────────────
    # A FAILURE HERE MUST NOT TAKE THE SERVER DOWN. Fusion is an accuracy
    # upgrade on top of a working single-model detector; if a member checkpoint
    # or its sidecar is missing, degrading to single-model serving keeps the
    # firewall up, which is strictly better than refusing to start. The failure
    # is logged loudly and surfaced on /health, never swallowed (cf. D5.5).
    fusion = None
    if config.FUSION_ENABLED:
        try:
            from backend.fusion import FusionEngine

            fusion = FusionEngine(
                config.FUSION_CHECKPOINTS, config.FUSION_WEIGHTS,
                config.FUSION_NORM_MEAN, config.FUSION_NORM_STD, device,
            )
            # A THRESHOLD IS ONLY MEANINGFUL WITH ITS SCORE SCALE (D7.8).
            # The fused score is a sigmoid-squashed z-sum, not d42's raw
            # sigmoid, so §4's ladder does not transfer. Swap in the ladder
            # calibrated for THIS scale, here, where fusion is switched on —
            # so the two can never be paired wrongly.
            config = replace(
                config,
                EMERGENCY_THRESHOLD=config.FUSION_EMERGENCY_THRESHOLD,
                SYNTHETIC_THRESHOLD=config.FUSION_SYNTHETIC_THRESHOLD,
                SUSPICIOUS_THRESHOLD=config.FUSION_SUSPICIOUS_THRESHOLD,
                SUSPICIOUS_RAW_THRESHOLD=config.FUSION_SUSPICIOUS_RAW_THRESHOLD,
            )
            logger.info(
                f"Verdict ladder switched to the fused scale: "
                f"EMERGENCY={config.EMERGENCY_THRESHOLD} "
                f"SYNTHETIC={config.SYNTHETIC_THRESHOLD} "
                f"SUSPICIOUS={config.SUSPICIOUS_THRESHOLD}"
            )
            # THE WIRE RATE IS THE ENSEMBLE'S REQUIREMENT, AND SAMPLE_RATE MUST
            # FOLLOW IT. The browser reads `sample_rate` from /config to decide
            # what to capture (D6.5). Leaving it at the single-model 8 kHz while
            # fusion needs 16 kHz would make the client send 8 kHz audio and the
            # 16 kHz member would run degraded — silently, because every frame
            # would still be the right byte count for the advertised contract.
            # Raising it here keeps SAMPLE_RATE, CHUNK_SAMPLES,
            # EXPECTED_FRAME_BYTES and /config consistent by construction.
            config = replace(
                config,
                SAMPLE_RATE=fusion.required_wire_rate,
                WIRE_SAMPLE_RATE=fusion.required_wire_rate,
            )
            logger.info(
                f"Wire raised to {config.SAMPLE_RATE} Hz for fusion "
                f"({config.CHUNK_SAMPLES} samples / "
                f"{config.EXPECTED_FRAME_BYTES} bytes per chunk)"
            )
        except Exception:
            logger.error(
                "Fusion failed to initialise; falling back to SINGLE-MODEL "
                "serving. The detector still works, at the pre-fusion accuracy "
                "(24.90% vs 20.26% eval EER).",
                exc_info=True,
            )
            fusion = None

    # Built AFTER fusion, because fusion may have raised the wire rate above.
    if fusion is not None:
        # REUSE the member whose native rate IS the wire rate, rather than
        # reloading a separate checkpoint against the raised config. Doing the
        # latter builds a model of a geometry no checkpoint on disk matches —
        # measured: 340,481 parameters, which is neither d42's 242,177 nor
        # d62's 569,857 — so the weights load partially and /health drops to
        # "degraded" with verified=False.
        #
        # In fused mode this model never produces the verdict (fusion overrides
        # the score); it exists so Grad-CAM has one concrete model to attribute
        # to. Picking the wire-rate member means it sees exactly the audio it
        # was trained on, with no resampling in between.
        gradcam_member = next(
            (m for m in fusion.members if m.sample_rate == config.SAMPLE_RATE),
            fusion.members[0],
        )
        model = gradcam_member.model
        feature_engine = gradcam_member.features
        # FusionMember already enforces what checkpoint_status reports: it
        # refuses to construct without a sidecar, verifies the rebuilt config
        # reproduces the sidecar's fingerprint, and loads with strict=True.
        # Recording that here keeps /health truthful instead of degraded-by-
        # omission — a permanently degraded health endpoint teaches operators
        # to ignore it, which is worse than no signal at all.
        model.checkpoint_status = {
            "verified": True,
            "fingerprint": gradcam_member.config.feature_fingerprint(),
            "missing_keys": 0,
            "unexpected_keys": 0,
            "verified_by": "fusion_member_strict_load",
        }
        logger.info(
            f"Grad-CAM attributed to {gradcam_member.checkpoint.name} "
            f"({gradcam_member.sample_rate} Hz, matches the wire)"
        )
    else:
        model = load_model(config)
        feature_engine = TelephonyFeatureFusionEngine(config).to(device).eval()

    history = CallHistory(config.DB_PATH)

    _server_state = ServerState(
        config=config,
        device=device,
        history=history,
        model=model,
        feature_engine=feature_engine,
        vad_model=vad_model,
        fusion=fusion,
    )

    logger.info("=" * 65)
    logger.info(
        f"  Scoring: {'FUSED (' + str(len(fusion.members)) + ' models)' if fusion else 'single-model'}"
    )
    logger.info(f"  SERVER READY — Listening on ws://{config.HOST}:{config.PORT}")
    logger.info("=" * 65)

    yield  # ← Server runs here

    # Shutdown
    logger.info("Server shutting down...")
    _server_state = None


app = FastAPI(
    title="Detect-Synth Firewall",
    description="Real-time synthetic voice detection over WebSocket",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware for frontend access. Origins + credentials come from Config
# (env-overridable via CORS_ALLOW_ORIGINS / CORS_ALLOW_CREDENTIALS). We do NOT
# use allow_origins=["*"] with allow_credentials=True — browsers reject that
# combination per the Fetch spec (credentials can't be sent to a wildcard
# origin), which silently breaks credentialed requests. See DECISION.md D1.2.
_cors_config = Config.from_env()
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(_cors_config.CORS_ALLOW_ORIGINS),
    allow_credentials=_cors_config.CORS_ALLOW_CREDENTIALS,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount preset audio files as static directory
_presets_dir = Path(__file__).parent / "presets"
if _presets_dir.exists():
    app.mount("/presets", StaticFiles(directory=str(_presets_dir)), name="presets")


# ═══════════════════════════════════════════════════════════════════
# §8  HTTP ENDPOINTS
# ═══════════════════════════════════════════════════════════════════


@app.get("/health")
async def health_check() -> JSONResponse:
    """
    Health check endpoint for container orchestrators and monitoring.

    Returns 200 with system status if the server is operational.
    Returns 503 if the model failed to load.
    """
    if _server_state is None or _server_state.model is None:
        return JSONResponse(
            status_code=503,
            content={"status": "unhealthy", "reason": "Model not loaded"},
        )

    return JSONResponse(
        status_code=200,
        content={
            # A model whose feature config cannot be verified may return
            # confident nonsense without raising (DECISION.md D5.4), so the
            # top-level status degrades and monitoring can alert on it.
            "status": (
                "healthy"
                if getattr(_server_state.model, "checkpoint_status", {}).get("verified")
                else "degraded"
            ),
            "device": str(_server_state.device),
            "model_precision": _server_state.config.MODEL_PRECISION,
            "active_connections": _server_state.active_connections,
            "max_connections": _server_state.config.MAX_CONNECTIONS,
            "vad_type": "silero" if _server_state.vad_model else "energy_fallback",
            "checkpoint": getattr(_server_state.model, "checkpoint_status", {}),
            # Fusion state (D7.5). `requested` vs `active` differ when fusion was
            # configured but failed to initialise — the server stays up on the
            # single-model path, and that degradation must be visible here
            # rather than inferred from a startup log nobody re-reads.
            "scoring": {
                "mode": "fused" if _server_state.fusion else "single_model",
                "fusion_requested": bool(_server_state.config.FUSION_ENABLED),
                "fusion_active": _server_state.fusion is not None,
                "members": (
                    [
                        {"checkpoint": m.checkpoint.name,
                         "sample_rate": m.sample_rate,
                         "weight": w}
                        for m, w in zip(_server_state.fusion.members,
                                        _server_state.fusion.weights)
                    ] if _server_state.fusion else []
                ),
                "wire_sample_rate": (
                    _server_state.config.WIRE_SAMPLE_RATE
                    or _server_state.config.SAMPLE_RATE
                ),
                "wire_rate_sufficient": (
                    (_server_state.config.WIRE_SAMPLE_RATE
                     or _server_state.config.SAMPLE_RATE)
                    >= _server_state.fusion.required_wire_rate
                    if _server_state.fusion else True
                ),
            },
        },
    )


@app.get("/config")
async def get_config() -> JSONResponse:
    """
    Return current server configuration for debugging and frontend setup.
    """
    if _server_state is None:
        return JSONResponse(status_code=503, content={"error": "Server not ready"})

    cfg = _server_state.config
    return JSONResponse(
        content={
            "sample_rate": cfg.SAMPLE_RATE,
            "chunk_duration_ms": cfg.CHUNK_DURATION_MS,
            "chunk_samples": cfg.CHUNK_SAMPLES,
            "expected_frame_bytes": cfg.EXPECTED_FRAME_BYTES,
            # The browser reads this instead of hardcoding its own silence gate
            # — one source of truth for a threshold applied on the client.
            "client_silence_gate_rms": cfg.CLIENT_SILENCE_GATE_RMS,
            # D7.11 — WHICH LADDER ACTUALLY DECIDES.
            #
            # This endpoint exists so the numbers the server reports are the
            # numbers it applies (D1.2). It had stopped being true: it published
            # only the per-chunk ladder while CALL_MEAN_ENABLED routes every
            # verdict through classify_call_verdict on the CALL ladder. A client
            # reading `emergency: 0.295` was reading a threshold that decides
            # nothing; the effective one is CALL_EMERGENCY_THRESHOLD = 0.45.
            #
            # Both are published now, and `active_ladder` names the one in force
            # so no reader has to infer it.
            "active_ladder": "call" if cfg.CALL_MEAN_ENABLED else "chunk",
            # D7.13 — a threshold is a property of a channel, so the channel
            # has to be visible. Silently serving corpus thresholds to a
            # microphone (or the reverse) is unreadable from the numbers alone.
            "channel_profile": cfg.CHANNEL_PROFILE,
            "call_thresholds": {
                "emergency": cfg.CALL_EMERGENCY_THRESHOLD,
                "synthetic": cfg.CALL_SYNTHETIC_THRESHOLD,
                "suspicious": cfg.CALL_SUSPICIOUS_THRESHOLD,
                "min_speech_chunks": cfg.CALL_MIN_SPEECH_CHUNKS,
                "escalate_consecutive": cfg.CALL_ESCALATE_CONSECUTIVE,
                "enabled": cfg.CALL_MEAN_ENABLED,
            },
            "thresholds": {
                "emergency": cfg.EMERGENCY_THRESHOLD,
                "emergency_consecutive": cfg.EMERGENCY_CONSECUTIVE,
                "synthetic": cfg.SYNTHETIC_THRESHOLD,
                "synthetic_consecutive": cfg.SYNTHETIC_CONSECUTIVE,
                "suspicious": cfg.SUSPICIOUS_THRESHOLD,
                "suspicious_raw": cfg.SUSPICIOUS_RAW_THRESHOLD,
                "threat_increment": cfg.THREAT_INCREMENT_THRESHOLD,
                "gradcam": cfg.GRADCAM_THRESHOLD,
                "vad": cfg.VAD_THRESHOLD,
            },
        },
    )


def gradcam_for_call(
    verdict: str,
    candidates: list[tuple[float, int, "torch.Tensor"]],
    model: "DetectSynthNet",
    config: Config,
) -> list[dict]:
    """
    Render Grad-CAM for a call that was FLAGGED, attributing to its most
    incriminating speech chunks. Returns [] for a call ruled GENUINE.

    D7.18 — WHY THIS IS TIED TO THE VERDICT AND NOT TO A CHUNK SCORE.

    Grad-CAM used to fire per chunk at `raw_score >= GRADCAM_THRESHOLD`
    (0.75). Two independent things were wrong with that.

    1. WRONG SCALE. 0.75 is a SINGLE-MODEL number, sitting between that
       ladder's SYNTHETIC (0.70) and EMERGENCY (0.85). Fusion z-normalizes
       and averages two members, which compresses the range — the fused
       ladder is 0.152 / 0.179 / 0.295. Every decision threshold got a
       FUSION_* counterpart when fusion landed; this one was missed, exactly
       the mismatch D7.10 fixed for the file path. So the gate sat far above
       anything a fused flagged call reaches.

    2. WRONG QUESTION, which no better number fixes. The verdict is
       CALL-level (mean over >= CALL_MIN_SPEECH_CHUNKS speech chunks, D7.9);
       the gate was chunk-level. Two different questions can always disagree,
       and measured across 10 files they disagreed completely:

         Sarvam raw #1/#2  SUSPICIOUS  peak 0.63/0.59  ->  no heatmap
         Human1 / Human2   (genuine)   peak 0.79/0.82  ->  heatmap
         Sarvam 3/4/5      GENUINE     peak ~0.82      ->  heatmap

       Not one flagged call produced an explanation, and both real humans
       did. An explanation that contradicts the decision is worse than none:
       it teaches the operator the display is noise.

    So: no score gate at all. If the call was flagged, explain it, pointing at
    the chunks that drove it. If it was not, there is nothing to explain.
    Compute stays conditional — the property the original design wanted — but
    conditioned on the verdict, which is the thing a viewer is asking about.

    Each region carries `chunk_index` and `t_start_ms` so the client can mark
    WHERE on the waveform the evidence is, rather than showing a floating
    heatmap with no position — the "at what point was it flagged" the product
    promises and the old single-image response could not answer.
    """
    if verdict in ("GENUINE", "INSUFFICIENT_EVIDENCE"):
        return []

    regions: list[dict] = []
    chunk_ms = config.CHUNK_DURATION_MS
    for score, chunk_index, features in candidates[: config.GRADCAM_TOP_K]:
        # threshold=0.0 — the call-level gate above already decided that this
        # call deserves an explanation. Passing the old per-chunk cut here
        # would re-impose the very bug this function exists to remove.
        cells = gradcam_cells(model=model, input_tensor=features)
        if cells is None:
            continue
        heatmap = conditional_gradcam(
            model=model, input_tensor=features, score=score, threshold=0.0
        )
        regions.append({
            "chunk_index": chunk_index,
            "t_start_ms": round((chunk_index - 1) * chunk_ms, 1),
            "t_end_ms": round(chunk_index * chunk_ms, 1),
            "score": round(score, 6),
            # The map as NUMBERS at its true 16x8 resolution (D7.20). The
            # client draws discrete cells from this; the PNG below is the
            # upscaled render kept only for clients that want an image.
            "grid": cells["grid"],
            "grid_rows": cells["rows"],
            "grid_cols": cells["cols"],
            "nyquist_hz": (config.WIRE_SAMPLE_RATE or config.SAMPLE_RATE) // 2,
            "heatmap_base64": heatmap,
        })
    return regions


# ═══════════════════════════════════════════════════════════════════
# §8b  ACCESS CONTROL — API KEY + RATE LIMIT  (DECISION.md D8.3)
# ═══════════════════════════════════════════════════════════════════
#
# Scope, deliberately narrow: ONE shared key checked at the boundary, and a
# per-IP request budget on the expensive endpoint. No accounts, no sessions,
# no roles. DetectSynth has a single class of user — there is no second role
# to distinguish, so a permission model would be machinery guarding nothing.
#
# Both are OFF by default (empty API_KEY, and the limiter is a no-op at 0), so
# local development and the test suite run exactly as before. They are turned
# on by environment when the service is exposed.


class _RateLimiter:
    """Fixed-window per-IP request counter.

    A fixed window, not a token bucket: the resource being protected is CPU
    measured in tens of milliseconds, the window is 60 s, and the burst
    behaviour at a boundary is irrelevant at that ratio. A token bucket would
    be more precise about something that does not matter here.
    """

    def __init__(self) -> None:
        self._hits: dict[str, tuple[int, float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str, limit_per_minute: int) -> bool:
        if limit_per_minute <= 0:
            return True
        now = time.time()
        window = int(now // 60)
        with self._lock:
            count, seen_window = self._hits.get(key, (0, window))
            if seen_window != window:
                count = 0
            count += 1
            self._hits[key] = (count, window)
            # Bound the dict: without this, one request per spoofed IP leaks
            # memory forever on a public host.
            if len(self._hits) > 10_000:
                self._hits = {
                    k: v for k, v in self._hits.items() if v[1] == window
                }
        return count <= limit_per_minute


_rate_limiter = _RateLimiter()


def require_api_key(x_api_key: Optional[str] = Header(None)) -> None:
    """Reject a request when an API key is configured and not presented.

    Absent API_KEY means open, which is correct for local use and for the
    tests. A default key baked into source would be worse than none: it would
    ship, never be rotated, and read as protection while providing none.
    """
    cfg = _server_state.config if _server_state else Config()
    if not cfg.API_KEY:
        return
    if x_api_key != cfg.API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


def enforce_rate_limit(request: Request) -> None:
    """Per-client budget on the inference endpoint."""
    cfg = _server_state.config if _server_state else Config()
    client = request.client.host if request.client else "unknown"
    if not _rate_limiter.allow(client, cfg.RATE_LIMIT_PER_MINUTE):
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded ({cfg.RATE_LIMIT_PER_MINUTE}/min)",
        )


class AudioDecodeError(Exception):
    """Raised when no available backend can decode an uploaded file."""


def _transcode_to_wav(src: str, dst: str) -> bool:
    """Last-resort decode via an external transcoder. True if dst was written."""
    if shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-v", "error", "-y", "-i", src, "-ac", "1", dst]
    elif shutil.which("afconvert"):  # macOS, always present
        cmd = ["afconvert", "-f", "WAVE", "-d", "LEI16", src, dst]
    else:
        return False
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=120)
    except (subprocess.SubprocessError, OSError):
        return False
    return os.path.getsize(dst) > 44 if os.path.exists(dst) else False


def decode_audio_bytes(audio_bytes: bytes, filename: str) -> tuple[torch.Tensor, int]:
    """
    Decode uploaded bytes to (waveform[channels, samples], sample_rate).

    D7.17 — the upload path used to be a single `torchaudio.load(BytesIO)`.
    That is the *least* tolerant decoder available, and it is the only one
    reachable from a buffer: torchaudio dispatches in-memory reads to
    libsndfile, and libsndfile fails on two entirely ordinary inputs.

      1. Phone-recorder MP3s carrying a damaged frame or a trailing tag.
         mpg123 tries to resync, gives up, and aborts the WHOLE read
         ("Unspecified internal error") instead of returning the audio it
         already decoded — a 32s recording is lost over ~1KB of trailing junk.
      2. .m4a / AAC, which libsndfile cannot open at all — even though
         `allowed_extensions` on /api/v1/analyze advertises .m4a. Every
         file in demo_recordings/ is .m4a, so the documented happy path
         returned HTTP 500 on the only recordings a demo would ever use.

    So decode by cascade, cheapest first:
      buffer (libsndfile)  ->  temp file (sox: tolerant, but path-only)
                           ->  external transcode to WAV (ffmpeg / afconvert).

    Raises AudioDecodeError with every backend's reason if all of them fail,
    so the endpoint can answer 415 with something actionable instead of 500.
    """
    import torchaudio

    attempts: list[str] = []

    try:
        return torchaudio.load(io.BytesIO(audio_bytes))
    except Exception as exc:  # noqa: BLE001 — every backend failure is in-scope
        attempts.append(f"buffer/libsndfile: {type(exc).__name__}")

    suffix = Path(filename).suffix.lower() or ".wav"
    tmpdir = tempfile.mkdtemp(prefix="detectsynth_upload_")
    try:
        src = os.path.join(tmpdir, f"input{suffix}")
        with open(src, "wb") as fh:
            fh.write(audio_bytes)

        for backend in ("sox", None):
            try:
                return torchaudio.load(src, backend=backend)
            except Exception as exc:  # noqa: BLE001
                attempts.append(f"file/{backend or 'auto'}: {type(exc).__name__}")

        dst = os.path.join(tmpdir, "decoded.wav")
        if _transcode_to_wav(src, dst):
            try:
                return torchaudio.load(dst)
            except Exception as exc:  # noqa: BLE001
                attempts.append(f"transcoded wav: {type(exc).__name__}")
        else:
            attempts.append("transcode: no usable ffmpeg/afconvert")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    raise AudioDecodeError(
        f"Could not decode '{filename}' with any backend ({'; '.join(attempts)})"
    )


def analyze_audio_file_sync(audio_bytes: bytes, filename: str) -> dict:
    """
    Process an uploaded audio file through the full DetectSynth pipeline.

    Supports .wav, .mp3, .flac, .ogg formats via torchaudio.
    Resamples to 8kHz, applies G.711 telephony transformation,
    pre-emphasis, and runs chunk-by-chunk classification.

    Returns aggregated classification results with per-chunk detail.
    """
    import torchaudio

    state = _server_state
    if state is None:
        raise RuntimeError("Server not initialized")

    config = state.config
    device = state.device
    t_start = time.perf_counter()

    # Decode audio file from bytes (cascading backends — see decode_audio_bytes)
    waveform, sr = decode_audio_bytes(audio_bytes, filename)

    # Convert to mono if stereo
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    waveform = waveform.squeeze(0)  # [num_samples]

    # Resample to 8kHz if needed
    if sr != config.SAMPLE_RATE:
        resampler = torchaudio.transforms.Resample(
            orig_freq=sr, new_freq=config.SAMPLE_RATE
        )
        waveform = resampler(waveform)

    # ─── Chunk FIRST, then preprocess per chunk (skew-parity with live) ──
    # The live path only ever sees one 500ms chunk, so rms normalization there
    # is per-chunk. To feed the model the identical distribution, the file path
    # must also chunk before preprocessing — normalizing the whole file then
    # slicing would rms over a different window than live and reintroduce skew.
    chunk_size = config.CHUNK_SAMPLES
    total_samples = waveform.shape[0]
    raw_chunks = []
    for start in range(0, total_samples - chunk_size + 1, chunk_size):
        raw_chunks.append(waveform[start : start + chunk_size])

    if not raw_chunks:
        return {
            "error": "Audio too short for analysis",
            "min_duration_ms": config.CHUNK_DURATION_MS,
        }

    # Apply the SAME canonical preprocessing used by live + train.
    chunks = [preprocess_chunk(c, config) for c in raw_chunks]

    # Process each chunk
    chunk_results = []
    all_scores = []
    final_gradcam = None
    consecutive_threats = 0
    # D7.18 — Grad-CAM candidates, retained rather than rendered. See the
    # gradcam_for_call() docstring: we cannot know which chunk is worth
    # explaining until the CALL verdict exists, which is after this loop.
    gradcam_candidates: list[tuple[float, int, torch.Tensor]] = []

    # D7.10 — the file path must reach the SAME verdict as the live path on the
    # same audio. It previously did not, in three independent ways, all found by
    # driving one preset through both paths:
    #
    #   1. it scored with state.model alone, bypassing the fusion engine, while
    #      the live path scored fused — two different models, two answers;
    #   2. it then judged those single-model scores against the FUSED thresholds
    #      the lifespan swaps in (§ fusion setup), i.e. one distribution's scores
    #      against another distribution's cut points;
    #   3. its `final_consecutive` counted the TRAILING run of threat chunks
    #      rather than the longest, so one quiet chunk at the end demoted a
    #      blatant spoof (median 0.9887) from EMERGENCY to SUSPICIOUS.
    #
    # Fixed by construction rather than by re-tuning: score through the same
    # engine, aggregate through the same call-evidence layer, classify with the
    # same function. Divergence is now impossible without changing the live path.
    session_for_file = SessionState(session_id="file_analysis")
    wire_rate = config.WIRE_SAMPLE_RATE or config.SAMPLE_RATE
    speech_scores: list[float] = []

    for i, chunk_audio in enumerate(chunks):
        # Lock PER CHUNK, not around the whole file (D7.11). The models and the
        # stateful VAD are shared with every live call; holding the lock for a
        # 40 s upload would stall real callers for the entire analysis, so an
        # upload interleaves with them one chunk at a time instead.
        with state.inference_lock:
            # VAD on the RAW chunk, before preprocessing — same gate, same
            # helper, same threshold as live. Silence must not enter the mean.
            is_speech = (
                speech_probability(raw_chunks[i], state.vad_model, config, device)
                >= config.VAD_THRESHOLD
            )
            chunk_audio = chunk_audio.to(device)

            with torch.no_grad():
                features = state.feature_engine(chunk_audio)  # [2, 64, 32]
                features = features.unsqueeze(0)  # [1, 2, 64, 32]
                score_tensor = state.model(features)  # [1, 1]
                raw_score = score_tensor.item()

                # Fusion, when active, is the authority on the score — exactly
                # as in process_chunk_sync. The single-model score above is
                # still computed because Grad-CAM needs one concrete model to
                # attribute to.
                if state.fusion is not None:
                    raw_window = raw_chunks[i].to(device)
                    if raw_window.shape[-1] < config.MODEL_WINDOW_SAMPLES:
                        reps = -(-config.MODEL_WINDOW_SAMPLES // raw_window.shape[-1])
                        raw_window = raw_window.repeat(reps)[: config.MODEL_WINDOW_SAMPLES]
                    raw_score, _member_scores = state.fusion.score(raw_window, wire_rate)

            # Retain this chunk as a Grad-CAM candidate instead of rendering
            # now. Rendering is deferred until the call verdict is known
            # (D7.18) — a heatmap is an explanation OF a decision, and the
            # decision does not exist yet. Only speech chunks can explain
            # anything; silence has no vocoder artifact to point at.
            gradcam_base64 = None
            if is_speech:
                gradcam_candidates.append((raw_score, i + 1, features.detach()))
                gradcam_candidates.sort(key=lambda c: -c[0])
                del gradcam_candidates[config.GRADCAM_TOP_K :]

        all_scores.append(raw_score)

        # Track consecutive threats (same threshold the live path uses — SSOT).
        if raw_score >= config.THREAT_INCREMENT_THRESHOLD:
            consecutive_threats += 1
        else:
            consecutive_threats = 0

        # Classify
        verdict, alert_level = classify_verdict(
            raw_score, raw_score, consecutive_threats, config
        )

        if is_speech:
            speech_scores.append(raw_score)

        chunk_results.append({
            "chunk_index": i + 1,
            "raw_score": round(raw_score, 6),
            "is_speech": is_speech,
            "verdict": verdict,
            "alert_level": alert_level,
            "gradcam_triggered": gradcam_base64 is not None,
        })

    # Aggregate results
    avg_score = sum(all_scores) / len(all_scores)
    max_score = max(all_scores)
    median_score = sorted(all_scores)[len(all_scores) // 2]

    # Longest run of consecutive threat chunks — NOT the trailing run. The old
    # code reset the counter on every quiet chunk and kept whatever survived to
    # the end, so a single low chunk at the tail erased all evidence before it.
    final_consecutive, _run = 0, 0
    for s in all_scores:
        if s >= config.THREAT_INCREMENT_THRESHOLD:
            _run += 1
            final_consecutive = max(final_consecutive, _run)
        else:
            _run = 0

    # Same decision layer as the live path (D7.9/D7.10). A file IS a call, so it
    # is judged on the mean over the whole call, held until there is enough
    # evidence, with the same hysteresis — not on a median of instantaneous
    # chunk scores that no live listener would ever see.
    if config.CALL_MEAN_ENABLED:
        # Replay the speech chunks IN ORDER through the same accumulator the
        # live path uses (D7.10 parity). The window statistic is order-
        # dependent, so summing totals here would silently compute something
        # the live path never computes.
        for _s in speech_scores:
            session_for_file.observe_speech_score(_s, config)
        call_mean_file = session_for_file.call_mean_score(config)
        for _ in range(config.CALL_ESCALATE_CONSECUTIVE):
            final_verdict, final_alert = classify_call_verdict(
                call_mean_file, session_for_file, config
            )
    else:
        call_mean_file = avg_score
        final_verdict, final_alert = classify_verdict(
            median_score, median_score, final_consecutive, config
        )

    # Now that the CALL verdict exists, explain it (D7.18).
    gradcam_regions = gradcam_for_call(
        final_verdict, gradcam_candidates, state.model, config
    )
    final_gradcam = gradcam_regions[0]["heatmap_base64"] if gradcam_regions else None

    processing_ms = (time.perf_counter() - t_start) * 1000

    # D8.4 — an upload IS a call, so it lands in the same audit trail the live
    # path uses. Same table, same columns; `source` is the only difference.
    if state.history is not None:
        state.history.record_call(
            session_id=f"file-{uuid.uuid4().hex[:12]}",
            source="file",
            filename=filename,
            duration_ms=(total_samples / config.SAMPLE_RATE) * 1000,
            total_chunks=len(chunks),
            speech_chunks=len(speech_scores),
            call_mean=call_mean_file,
            peak_score=max_score,
            verdict=final_verdict,
            alert_level=final_alert,
            scoring_mode="fused" if state.fusion is not None else "single-model",
            channel_profile=config.CHANNEL_PROFILE,
            chunk_scores=[
                (c["chunk_index"], c["raw_score"], c["is_speech"])
                for c in chunk_results
            ],
            evidence_regions=gradcam_regions,
        )

    return {
        "version": "1.0",
        "mode": "file_analysis",
        "filename": filename,
        "audio_duration_ms": round((total_samples / config.SAMPLE_RATE) * 1000, 1),
        "total_chunks": len(chunks),
        "processing_time_ms": round(processing_ms, 2),
        "classification": {
            "verdict": final_verdict,
            "alert_level": final_alert,
            "median_score": round(median_score, 6),
            "average_score": round(avg_score, 6),
            "max_score": round(max_score, 6),
        },
        # Same shape the WebSocket emits, so a client renders one path's
        # evidence with the other's code and any divergence is visible.
        #
        # D7.14 — this block previously said `min_required` while the WebSocket
        # said `chunks_required`, and it omitted `evidence_ready` entirely. A
        # client written against one path silently read `undefined` from the
        # other and fell back to a hardcoded default that happened to match.
        # The parity D7.10 established is about the CONTRACT, not only the
        # verdict: same meaning, same key.
        "call_evidence": {
            "mean_score": round(call_mean_file, 6),
            "speech_chunks": len(speech_scores),
            "chunks_required": config.CALL_MIN_SPEECH_CHUNKS,
            "evidence_ready": bool(
                config.CALL_MEAN_ENABLED
                and len(speech_scores) >= config.CALL_MIN_SPEECH_CHUNKS
            ),
            "pending_tier": session_for_file.pending_tier[0],
            "escalation_progress": session_for_file.pending_tier_count,
            "escalation_required": config.CALL_ESCALATE_CONSECUTIVE,
            "driven_by": (
                "call_mean"
                if config.CALL_MEAN_ENABLED
                and len(speech_scores) >= config.CALL_MIN_SPEECH_CHUNKS
                else "insufficient_evidence"
            ),
            "longest_threat_run": final_consecutive,
            # D8.6 — THE FOUR KEYS THE FILE PATH NEVER SENT.
            #
            # The live path has reported these since D7.15/D7.16; the file path
            # never did. So the console zeroed them for uploads — literally
            # `provisional={source === "file" ? 0 : provisional}` — and an
            # upload that fell short of the evidence minimum rendered
            # "NOT ENOUGH SPEECH" with nothing behind it, while the server held
            # a median of 0.6651 and 23 of 25 speech chunks above the SYNTHETIC
            # threshold. The model was certain and the product looked blank.
            #
            # Every value here was already computed — `observe_speech_score`
            # runs on this path too. They were simply not serialised. Nothing
            # about the verdict changes; four keys stop being absent.
            #
            # Diagnostics only, on both paths. Reported, never used to decide
            # (D7.15) — a capture meter that could move the verdict would be a
            # second, unvalidated decision path.
            "provisional_score": round(
                session_for_file.call_score_sum / session_for_file.call_speech_chunks, 6
            ) if session_for_file.call_speech_chunks else 0.0,
            "peak_score": round(session_for_file.call_peak_score, 4),
            "strong_chunks": session_for_file.call_strong_chunks,
            "strong_fraction": round(
                session_for_file.call_strong_chunks / session_for_file.call_speech_chunks, 4
            ) if session_for_file.call_speech_chunks else 0.0,
        },
        "scoring_mode": "fused" if state.fusion is not None else "single_model",
        "explainability": {
            "gradcam_triggered": final_gradcam is not None,
            "gradcam_base64": final_gradcam,
            # Every explained region, with its position in the call, so the UI
            # can mark the waveform instead of floating one unanchored image.
            "gradcam_regions": gradcam_regions,
        },
        "chunks": chunk_results,
        "device_info": {
            "compute_device": str(device),
            "model_precision": config.MODEL_PRECISION,
        },
    }


@app.post("/api/v1/analyze")
async def analyze_file(
    request: Request,
    file: UploadFile = File(...),
    _key: None = Depends(require_api_key),
    _rate: None = Depends(enforce_rate_limit),
) -> JSONResponse:
    """
    Analyze an uploaded audio file for synthetic voice detection.

    Accepts .wav, .mp3, .flac, .ogg formats.
    Returns full classification with per-chunk breakdown and Grad-CAM.
    """
    if _server_state is None:
        return JSONResponse(status_code=503, content={"error": "Server not ready"})

    # Validate file type
    allowed_extensions = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
    filename = file.filename or "unknown.wav"
    ext = Path(filename).suffix.lower()
    if ext not in allowed_extensions:
        return JSONResponse(
            status_code=400,
            content={"error": f"Unsupported file type: {ext}. Allowed: {allowed_extensions}"},
        )

    # D8.2 — read in bounded chunks and stop the moment the cap is passed.
    # `await file.read()` pulled the WHOLE upload into memory before anything
    # checked its size, so the only defence against a 2 GB request was that
    # nobody had sent one yet. Streaming means an oversized upload costs one
    # chunk of memory, not all of it.
    max_bytes = _server_state.config.MAX_UPLOAD_BYTES
    buf = bytearray()
    while True:
        piece = await file.read(1024 * 1024)
        if not piece:
            break
        buf.extend(piece)
        if len(buf) > max_bytes:
            return JSONResponse(
                status_code=413,
                content={
                    "error": f"File exceeds the {max_bytes // (1024 * 1024)} MB limit."
                },
            )
    audio_bytes = bytes(buf)
    if len(audio_bytes) < 1000:
        return JSONResponse(
            status_code=400,
            content={"error": "File too small to contain audio data"},
        )

    # Process in thread pool to avoid blocking event loop
    try:
        result = await asyncio.to_thread(
            analyze_audio_file_sync, audio_bytes, filename
        )
        return JSONResponse(content=result)
    except AudioDecodeError as e:
        # A file we cannot read is the caller's problem to fix, not a server
        # fault — say so with 415 and name the file, so the UI can tell the
        # user to re-export rather than showing a bare "internal error".
        logger.warning(f"Undecodable upload '{filename}': {e}")
        return JSONResponse(
            status_code=415,
            content={
                "error": f"Could not decode '{filename}'. The file may be "
                         f"truncated or use an unsupported codec. "
                         f"Re-export it as WAV and try again."
            },
        )
    except Exception as e:
        logger.error(f"File analysis failed: {type(e).__name__}: {e}")
        return JSONResponse(
            status_code=500,
            content={"error": f"Analysis failed: {str(e)}"},
        )


@app.get("/api/v1/calls")
async def list_calls(
    limit: int = 50,
    verdict: Optional[str] = None,
    _key: None = Depends(require_api_key),
) -> JSONResponse:
    """
    Recent calls, newest first. Optionally filtered to one verdict tier.

    D8.4 — the audit trail. A firewall that accuses a caller has to be able to
    answer "show me that call" afterwards; until this existed, the evidence
    lived in a browser tab and died with it.
    """
    if _server_state is None:
        return JSONResponse(status_code=503, content={"error": "Server not ready"})
    limit = max(1, min(limit, 200))
    calls = _server_state.history.list_calls(limit=limit, verdict=verdict) \
        if _server_state.history else []
    return JSONResponse(content={"count": len(calls), "calls": calls})


@app.get("/api/v1/calls/{session_id}")
async def get_call(
    session_id: str,
    _key: None = Depends(require_api_key),
) -> JSONResponse:
    """One call in full: summary, per-chunk scores, and evidence regions."""
    if _server_state is None:
        return JSONResponse(status_code=503, content={"error": "Server not ready"})
    call = _server_state.history.get_call(session_id) \
        if _server_state.history else None
    if call is None:
        return JSONResponse(status_code=404, content={"error": "Call not found"})
    return JSONResponse(content=call)


# ═══════════════════════════════════════════════════════════════════
# §9  WEBSOCKET ENDPOINT — THE FIREWALL
# ═══════════════════════════════════════════════════════════════════


@app.websocket("/ws/v1/firewall")
async def firewall_websocket(websocket: WebSocket) -> None:
    """
    Real-time synthetic voice detection WebSocket endpoint.

    Protocol:
        1. Client sends WebSocket upgrade request
        2. Server accepts and creates session state
        3. Client sends binary frames (int16 PCM, 8kHz, mono)
        4. Server responds with JSON verdict per frame
        5. Connection closes on client disconnect, timeout, or error

    Binary Frame Format:
        - int16 PCM, little-endian
        - 8000 Hz sample rate, mono channel
        - Expected size: 8000 bytes (500ms × 8000Hz × 2 bytes)
        - Accepted range: 1600-16000 bytes (100ms-1000ms)

    Concurrency:
        - PyTorch inference runs in asyncio.to_thread()
        - Event loop stays responsive for other connections
        - Each connection has isolated session state
    """
    state = _server_state
    if state is None:
        await websocket.close(code=1011, reason="Server not initialized")
        return

    # ─── Connection Limit Check ───────────────────────────────────
    if state.active_connections >= state.config.MAX_CONNECTIONS:
        await websocket.close(
            code=1013,
            reason=f"Server at capacity ({state.config.MAX_CONNECTIONS} connections)",
        )
        return

    # ─── Accept Connection ────────────────────────────────────────
    await websocket.accept()
    state.active_connections += 1
    session = SessionState()

    logger.info(
        f"[{session.session_id}] Connected "
        f"(active: {state.active_connections}/{state.config.MAX_CONNECTIONS})"
    )

    try:
        while True:
            # ─── Receive Binary Frame ─────────────────────────────
            try:
                frame_bytes = await asyncio.wait_for(
                    websocket.receive_bytes(),
                    timeout=state.config.IDLE_TIMEOUT_SEC,
                )
            except asyncio.TimeoutError:
                logger.info(
                    f"[{session.session_id}] Idle timeout "
                    f"({state.config.IDLE_TIMEOUT_SEC}s). Disconnecting."
                )
                await websocket.close(code=1000, reason="Idle timeout")
                break

            # ─── Session Duration Check ───────────────────────────
            elapsed = time.perf_counter() - session.start_time
            if elapsed > state.config.MAX_SESSION_SEC:
                logger.info(
                    f"[{session.session_id}] Max session duration reached "
                    f"({state.config.MAX_SESSION_SEC}s). Disconnecting."
                )
                await websocket.close(code=1000, reason="Max session duration")
                break

            # ─── Validate Frame ───────────────────────────────────
            error_msg = validate_frame(frame_bytes, state.config)
            if error_msg is not None:
                await websocket.send_json({
                    "version": "1.0",
                    "error": error_msg,
                    "session_id": session.session_id,
                    "chunk_index": session.chunk_index,
                })
                continue  # Don't disconnect — allow retry

            # ─── Process in Thread Pool ───────────────────────────
            # Offload blocking PyTorch operations to keep the asyncio event
            # loop responsive. process_chunk_locked serialises the actual
            # inference: the models and the stateful Silero VAD are shared, and
            # three concurrent threads through them crashed the process (D7.11).
            response = await asyncio.to_thread(
                process_chunk_locked,
                frame_bytes,
                session,
                state,
            )

            # ─── Send Response ────────────────────────────────────
            await websocket.send_json(response)

            # Log significant events
            alert = response["classification"]["alert_level"]
            if alert in ("CRITICAL", "EMERGENCY"):
                logger.warning(
                    f"[{session.session_id}] THREAT DETECTED — "
                    f"Verdict: {response['classification']['verdict']} │ "
                    f"Score: {response['classification']['raw_score']:.4f} │ "
                    f"Chunk: {response['chunk_index']}"
                )
            else:
                logger.info(
                    f"[{session.session_id}] GENUINE SPEECH — "
                    f"Verdict: {response['classification']['verdict']} │ "
                    f"Score: {response['classification']['raw_score']:.4f} │ "
                    f"Chunk: {response['chunk_index']}"
                )

    except WebSocketDisconnect:
        logger.info(
            f"[{session.session_id}] Client disconnected "
            f"(chunks: {session.chunk_index})"
        )
    except Exception as e:
        logger.error(
            f"[{session.session_id}] Error: {type(e).__name__}: {e}",
            exc_info=True,
        )
        try:
            await websocket.close(code=1011, reason="Internal server error")
        except Exception:
            pass  # Connection may already be closed
    finally:
        state.active_connections -= 1
        elapsed = time.perf_counter() - session.start_time

        # D8.4 — commit the call once, here. Writing per chunk would put disk
        # I/O inside the real-time loop; a call is reviewed after it ends.
        # Only calls with actual speech are stored — an accidental connect
        # that streamed silence is not a call anyone will look for.
        if state.history is not None and session.call_speech_chunks > 0:
            speech = [s_ for _, s_, sp in session.recorded_chunks if sp]
            state.history.record_call(
                session_id=session.session_id,
                source="live",
                filename=None,
                duration_ms=elapsed * 1000,
                total_chunks=session.chunk_index,
                speech_chunks=session.call_speech_chunks,
                call_mean=session.call_mean_score(state.config),
                peak_score=session.call_peak_score,
                verdict=session.shown_tier[0],
                alert_level=session.shown_tier[1],
                scoring_mode="fused" if state.fusion is not None else "single-model",
                channel_profile=state.config.CHANNEL_PROFILE,
                chunk_scores=session.recorded_chunks,
                evidence_regions=session.gradcam_rendered,
            )

        logger.info(
            f"[{session.session_id}] Session ended — "
            f"Duration: {elapsed:.1f}s │ "
            f"Chunks: {session.chunk_index} │ "
            f"Active: {state.active_connections}"
        )


# ═══════════════════════════════════════════════════════════════════
# §10  STANDALONE EXECUTION
# ═══════════════════════════════════════════════════════════════════


if __name__ == "__main__":
    import uvicorn
    import signal
    import subprocess

    # Build config from env / .env first so the port we free matches the port
    # uvicorn binds (both come from config.PORT — env-overridable). See D1.2.
    config = Config.from_env()

    # Kill any zombie process holding the configured port
    try:
        result = subprocess.run(
            ["lsof", "-ti", f":{config.PORT}"],
            capture_output=True, text=True, timeout=5
        )
        if result.stdout.strip():
            for pid in result.stdout.strip().split("\n"):
                try:
                    os.kill(int(pid), signal.SIGKILL)
                except (ProcessLookupError, ValueError):
                    pass
            import time as _time
            _time.sleep(0.5)
    except Exception:
        pass

    uvicorn.run(
        "backend.main:app",
        host=config.HOST,
        port=config.PORT,
        log_level=config.LOG_LEVEL,
        reload=False,  # Disable for production (model stays in memory)
        workers=1,     # Single worker — model is not fork-safe
    )
