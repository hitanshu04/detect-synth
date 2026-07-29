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
import logging
import os
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.config import Config
from backend.features import TelephonyFeatureFusionEngine
from backend.model import DetectSynthNet, conditional_gradcam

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

    Initialized ONCE at application startup and shared (read-only) across
    all WebSocket connections. Models are loaded to the dynamically
    resolved device and kept in memory for the server's lifetime.
    """

    config: Config
    device: torch.device
    model: DetectSynthNet
    feature_engine: TelephonyFeatureFusionEngine
    vad_model: Optional[Any] = None  # Silero VAD or None for fallback
    active_connections: int = 0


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

    # Moving average window (deque auto-drops oldest when full)
    score_window: deque = field(
        default_factory=lambda: deque(maxlen=3)
    )

    def smoothed_score(self) -> float:
        """
        Compute the smoothed score from the moving average window.

        Smoothing reduces false positives from single noisy chunks.
        A window of 3 means a genuine→synthetic transition takes
        2-3 consecutive threat chunks to fully register.
        """
        if not self.score_window:
            return 0.0
        return sum(self.score_window) / len(self.score_window)


# ═══════════════════════════════════════════════════════════════════
# §3  DECISION ROUTER
# ═══════════════════════════════════════════════════════════════════


def classify_verdict(
    raw_score: float,
    smoothed_score: float,
    config: Config,
) -> tuple[str, str]:
    """
    Route the detection score to a verdict and alert level.

    Implements the dual-threshold decision tree:

        score ≥ 0.98 → EMERGENCY (short-circuit, no smoothing)
        smoothed ≥ 0.70 → SYNTHETIC (confirmed threat)
        smoothed ≥ 0.40 → SUSPICIOUS (elevated monitoring)
        else → GENUINE (clean frame)

    Args:
        raw_score:     Instantaneous model output [0.0, 1.0].
        smoothed_score: Moving average over last 3 chunks.
        config:         Configuration with threshold values.

    Returns:
        Tuple of (verdict, alert_level).
        verdict: "GENUINE" | "SUSPICIOUS" | "SYNTHETIC" | "EMERGENCY"
        alert_level: "SECURE" | "ELEVATED" | "CRITICAL" | "EMERGENCY"
    """
    # Emergency short-circuit: bypass smoothing for extreme scores
    if raw_score >= config.EMERGENCY_THRESHOLD:
        return "EMERGENCY", "EMERGENCY"

    # Standard smoothed classification
    if smoothed_score >= config.SYNTHETIC_THRESHOLD:
        return "SYNTHETIC", "CRITICAL"
    elif smoothed_score >= 0.40:
        return "SUSPICIOUS", "ELEVATED"
    else:
        return "GENUINE", "SECURE"


# ═══════════════════════════════════════════════════════════════════
# §4  AUDIO PROCESSING UTILITIES
# ═══════════════════════════════════════════════════════════════════


def rms_normalize(audio: torch.Tensor, target_rms: float = 0.1) -> torch.Tensor:
    """
    RMS-normalize a waveform to a target loudness level.

    Telephony audio arrives at wildly varying amplitudes depending on
    carrier, handset, and microphone. RMS normalization ensures
    consistent input scale for the feature extractor.

    Args:
        audio:      1D float32 tensor.
        target_rms: Desired RMS amplitude (default: 0.1 = -20dBFS).

    Returns:
        Normalized audio tensor. Returns zeros if input is silence.
    """
    current_rms = torch.sqrt(torch.mean(audio ** 2))
    if current_rms < 1e-8:
        return audio  # Silence — don't amplify noise floor
    return audio * (target_rms / current_rms)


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

    # Ensure exactly CHUNK_SAMPLES length
    if audio_tensor.shape[0] > config.CHUNK_SAMPLES:
        audio_tensor = audio_tensor[: config.CHUNK_SAMPLES]
    elif audio_tensor.shape[0] < config.CHUNK_SAMPLES:
        audio_tensor = torch.nn.functional.pad(
            audio_tensor, (0, config.CHUNK_SAMPLES - audio_tensor.shape[0])
        )

    # ─── Step 2: RMS Normalization ────────────────────────────────
    audio_tensor = rms_normalize(audio_tensor)

    # ─── Step 3: Voice Activity Detection ─────────────────────────
    if state.vad_model is not None:
        try:
            state.vad_model.reset_states()
            # Silero VAD expects audio on CPU
            vad_input = audio_tensor.cpu() if device.type != "cpu" else audio_tensor
            speech_prob = state.vad_model(vad_input, config.SAMPLE_RATE).item()
        except Exception:
            speech_prob = energy_vad_fallback(audio_tensor)
    else:
        speech_prob = energy_vad_fallback(audio_tensor)

    is_speech = speech_prob >= config.VAD_THRESHOLD

    # ─── Step 4-6: Classification (only if speech detected) ───────
    raw_score = 0.0
    gradcam_base64 = None

    if is_speech:
        # Step 4: Feature extraction
        with torch.no_grad():
            features = state.feature_engine(audio_tensor)  # [2, 64, 32]
            features = features.unsqueeze(0)  # [1, 2, 64, 32] (add batch dim)

            # Step 5: Model inference
            score_tensor = state.model(features)  # [1, 1]
            raw_score = score_tensor.item()

        # Update moving average window
        session.score_window.append(raw_score)

        # Step 7: Conditional Grad-CAM (separate from no_grad inference)
        if raw_score >= config.GRADCAM_THRESHOLD:
            gradcam_base64 = conditional_gradcam(
                model=state.model,
                input_tensor=features,
                score=raw_score,
                threshold=config.GRADCAM_THRESHOLD,
            )

    # ─── Step 6: Decision Routing ─────────────────────────────────
    smoothed = session.smoothed_score()
    verdict, alert_level = classify_verdict(raw_score, smoothed, config)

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
        },
        "device_info": {
            "compute_device": str(device),
            "model_precision": config.MODEL_PRECISION,
        },
    }

    return response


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

    if checkpoint_path.exists():
        try:
            # Attempt to load quantized or regular state dict
            state_dict = torch.load(
                checkpoint_path,
                map_location=config.DEVICE,
                weights_only=True,
            )
            model.load_state_dict(state_dict, strict=False)
            logger.info(f"Model loaded from: {checkpoint_path}")
        except Exception as e:
            logger.warning(
                f"Could not load checkpoint ({type(e).__name__}: {e}). "
                f"Using randomly initialized weights."
            )
    else:
        logger.warning(
            f"No checkpoint found at {checkpoint_path}. "
            f"Using randomly initialized weights. "
            f"Run 'python -m backend.train --dry-run' to generate weights."
        )

    model = model.to(config.DEVICE).eval()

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

    config = Config()
    device = config.DEVICE

    logger.info(f"Device resolved: {device}")

    # Load models
    model = load_model(config)
    feature_engine = TelephonyFeatureFusionEngine(config).to(device).eval()
    vad_model = load_vad_model()

    _server_state = ServerState(
        config=config,
        device=device,
        model=model,
        feature_engine=feature_engine,
        vad_model=vad_model,
    )

    logger.info("=" * 65)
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

# CORS middleware for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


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
            "status": "healthy",
            "device": str(_server_state.device),
            "model_precision": _server_state.config.MODEL_PRECISION,
            "active_connections": _server_state.active_connections,
            "max_connections": _server_state.config.MAX_CONNECTIONS,
            "vad_type": "silero" if _server_state.vad_model else "energy_fallback",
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
            "thresholds": {
                "emergency": cfg.EMERGENCY_THRESHOLD,
                "synthetic": cfg.SYNTHETIC_THRESHOLD,
                "gradcam": cfg.GRADCAM_THRESHOLD,
                "vad": cfg.VAD_THRESHOLD,
            },
        },
    )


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
            # Offload blocking PyTorch operations to keep
            # the asyncio event loop responsive.
            response = await asyncio.to_thread(
                process_chunk_sync,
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

    config = Config()
    uvicorn.run(
        "backend.main:app",
        host=config.HOST,
        port=config.PORT,
        log_level=config.LOG_LEVEL,
        reload=False,  # Disable for production (model stays in memory)
        workers=1,     # Single worker — model is not fork-safe
    )
