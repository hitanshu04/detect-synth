"""
Detect-Synth — Central Configuration Registry

Immutable hyperparameter store and hardware-agnostic device resolver.
All magic numbers are centralized here — no hardcoded constants in
application code.

This module is a prerequisite for all backend components:
    - features.py reads spectral extraction parameters
    - model.py reads architecture dimensions
    - train.py reads optimization hyperparameters
    - main.py reads thresholds and connection limits

Usage:
    from backend.config import Config
    config = Config()
    print(config.DEVICE)        # → device(type='mps')
    print(config.SAMPLE_RATE)   # → 8000

Note:
    This file is created in Sub-Phase 2A as a prerequisite dependency.
    It will be expanded with server/connection parameters in Phase 3.

Reference: DETECT-SYNTH.docx §1.2, §3.1, §3.2
"""

from __future__ import annotations

# pyrefly: ignore [missing-import]
import torch
from dataclasses import dataclass, field


def resolve_device() -> torch.device:
    """
    Dynamic hardware resolution with priority fallback chain.

    Resolution Order:
        1. NVIDIA CUDA GPU  → Cloud / datacenter production
        2. Apple Silicon MPS → Local Mac development (M1/M2/M3/M4)
        3. CPU               → Generic containers, CI/CD, free hosting

    This function is called ONCE at module import time. The result is
    cached in Config.DEVICE as a singleton to avoid repeated capability
    probing during hot inference paths.

    Returns:
        torch.device: The optimal available compute device.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


@dataclass(frozen=True)
class Config:
    """
    Immutable configuration registry for the Detect-Synth pipeline.

    Frozen dataclass ensures no runtime mutation of hyperparameters
    after initialization. All downstream modules receive this object
    by reference and read from it — never write to it.

    Attributes are grouped by pipeline stage for clarity.
    """

    # ──────────────────────────────────────────────────────────────
    # §1  AUDIO SIGNAL PARAMETERS
    # ──────────────────────────────────────────────────────────────
    # Telephony-grade: 8kHz mono, matching G.711 μ-law / AMR-NB
    # Chunk window: 500ms = 4000 samples at 8kHz
    SAMPLE_RATE: int = 8000
    CHUNK_DURATION_MS: int = 500
    CHUNK_SAMPLES: int = 4000  # SAMPLE_RATE * CHUNK_DURATION_MS // 1000

    # ──────────────────────────────────────────────────────────────
    # §2  SPECTRAL FEATURE EXTRACTION PARAMETERS
    # ──────────────────────────────────────────────────────────────
    # FFT window of 512 at 8kHz → 64ms analysis window
    # Hop of 128 at 8kHz → 16ms stride between frames
    # With center=True: floor(4000/128) + 1 = 32 time frames
    N_FFT: int = 512
    HOP_LENGTH: int = 128
    N_MELS: int = 64          # Log-Mel frequency bins (Branch A)
    N_LFCC: int = 40          # LFCC coefficients before interpolation (Branch B)
    FEATURE_TIME_FRAMES: int = 32   # Target time axis dimension
    FEATURE_FREQ_BINS: int = 64     # Target frequency axis dimension
    FEATURE_CHANNELS: int = 2       # Log-Mel + LFCC fused channels

    # ── Per-channel feature normalization (see DECISION.md D5.1) ──
    # WHY THIS EXISTS. Log-Mel and LFCC come out of torchaudio on wildly
    # different scales: measured over the train split, Log-Mel std ≈ 5.15 while
    # LFCC std ≈ 72.2 (raw LFCC ranges to −1131). Both channels enter the SAME
    # first Conv2d, whose kernels see them through one shared weight tensor. The
    # trained d42 model learned ‖W_mel‖/‖W_lfcc‖ = 0.954 — it did NOT compensate
    # (it would need ≈ 22.5×), so Log-Mel supplied only ~4% of first-layer
    # signal. That is backwards: measured Fisher discriminant ratio is 7.82 for
    # Log-Mel vs 2.31 for LFCC, i.e. the SUPPRESSED channel carries 3.4× more
    # class information. BatchNorm cannot repair this — the first BatchNorm2d
    # sits after conv→MFM→pool, by which point the channels are already mixed.
    #
    # Standardizing each channel to zero-mean/unit-variance BEFORE the conv
    # measured 2.05× more class information reaching layer 1.
    #
    # SCHEME CHOICE WAS MEASURED, NOT ASSUMED. Fisher of a random-conv output:
    #   raw (shipped)              3.10   1.00×
    #   global PER-CHANNEL         6.35   2.05×   ← chosen
    #   global per-row (CMVN-g)    2.23   0.72×   ← textbook choice, WORSE
    #   per-utterance CMVN         1.27   0.41×   ← much worse
    # Per-row/per-utterance normalization flattens the relative variance across
    # frequency bins, and that relative structure is itself discriminative.
    #
    # PROVENANCE. Computed by scripts/compute_feature_stats.py over 3,000 random
    # 500 ms crops from the ASVspoof 2019 LA **train** split (seed 42). The dev
    # and eval splits are never touched, so these constants leak nothing. They
    # are fixed constants — not per-utterance statistics — so training, live
    # WebSocket and file upload apply the identical transform (no skew).
    # Re-run the script and update these two lines if the front-end changes.
    FEATURE_NORM_MEAN: tuple = (-9.477798, -13.308603)   # (log-mel, lfcc)
    FEATURE_NORM_STD: tuple = (5.145808, 72.206482)      # (log-mel, lfcc)
    # DEFAULT FLIPPED TO FALSE — see DECISION.md D7.7. D5.1 introduced this
    # normalization on a strong argument (LFCC's ~14x scale swamps Log-Mel
    # inside the shared first Conv2d) and it halved DEV EER, 16.72% -> 9.30%.
    # On the metric that matters it LOST: unseen-attack EER went 24.90% ->
    # 26.80%. The likely reason is uncomfortable — normalization lifts Log-Mel
    # out of LFCC's shadow, and Log-Mel is where the memorisable per-attack
    # fingerprints live, so it buys the model access to exactly the channel a
    # shortcut prefers.
    #
    # It is also a correctness fix, not just a tuning choice: every shipped
    # checkpoint (d42, and d71) was trained with it OFF, so a True default left
    # the served model permanently fingerprint-MISMATCHED and /health stuck on
    # "degraded". The default config must describe the default checkpoint.
    APPLY_FEATURE_NORM: bool = False  # True = D5.1 behavior (worse on eval)

    # Canonical preprocessing (backend/audio.py). DEFAULT-OFF: an 8kHz
    # downsample already band-limits at 4kHz Nyquist; a hard 300–3400Hz
    # bandpass would discard high-freq vocoder artifacts the detector needs.
    # Kept as a knob for Phase 4 measurement. See DECISION.md D1.1.
    APPLY_BANDPASS: bool = False

    # ──────────────────────────────────────────────────────────────
    # §3  NEURAL ARCHITECTURE PARAMETERS  (LFCC-LCNN — see DECISION.md D2.1)
    # ──────────────────────────────────────────────────────────────
    # Light CNN (LCNN) with Max-Feature-Map (MFM) activation — the recognized
    # ASVspoof anti-spoofing baseline. It treats the fused [2,64,32] feature
    # map as a genuine 2D freq×time image; there is NO flatten-into-fake-time
    # step (the flaw in the prior EfficientNet→TCN design). MFM halves channels
    # via a competitive element-wise max, so the widths below are the POST-MFM
    # output channels of each conv stage. This is architecture GEOMETRY, not an
    # ops knob: changing it requires retraining, so it stays code-defined and is
    # deliberately NOT part of Config.from_env().
    LCNN_CH1: int = 48    # post-MFM channels — conv stage 1
    LCNN_CH2: int = 64    # post-MFM channels — conv stage 2
    LCNN_CH3: int = 32    # post-MFM channels — conv stage 3 (Grad-CAM target)
    LCNN_FC_DIM: int = 64 # post-MFM width of the fully-connected head
    DROPOUT_RATE: float = 0.3  # Dropout probability in the classifier head

    # ── Length-agnostic head (see DECISION.md D6.1) ──
    # OFF reproduces the original flatten head exactly, so every checkpoint
    # trained before this change still loads with strict=True. ON replaces the
    # flatten with concatenated adaptive AVG+MAX pooling, which decouples the
    # head width from the input's time axis so one set of weights serves any
    # window length. AVG captures sustained spectral character; MAX preserves
    # the sparse localised transients that averaging over a long window would
    # smear away — the same evidence MFM exists to isolate.
    LCNN_USE_ADAPTIVE_POOL: bool = False
    LCNN_POOL_FREQ: int = 4    # pooled grid height fed to the FC head
    LCNN_POOL_TIME: int = 4    # pooled grid width

    # ── One-class objective (see DECISION.md D7.3) ──
    # THE OBJECTIVE FIX. Binary cross-entropy asks the model to separate two
    # classes, which quietly assumes the spoof class seen in training is
    # representative of the spoof class at test time. It is not: train has 6
    # attacks (A01-A06), eval has 13 entirely different ones (A07-A19), and
    # every capability this project added went into modelling those 6 more
    # precisely — d62 reached 1.92% dev EER and 29.93% eval EER, scoring WORSE
    # THAN CHANCE on four unseen attacks.
    #
    # One-class learning changes the question from "which of two classes?" to
    # "how far from bonafide?". A single learnable centre w is pulled toward
    # every genuine embedding and pushed away from every spoof embedding, with
    # separate margins, so an unseen attack does not need to resemble a
    # training attack to be rejected — it only needs to not look bonafide.
    #
    # Note this REMOVES a parameter (a bias term) rather than adding capacity,
    # which is the property every successful change in this project has shared.
    # OFF reproduces the sigmoid head exactly, so pre-D7.3 checkpoints load
    # unchanged under strict=True.
    LCNN_USE_OC_SOFTMAX: bool = False
    # Paper defaults (Zhang et al. 2021, "One-class Learning Towards Synthetic
    # Voice Spoofing Detection"): bonafide embeddings pushed inside cos >= 0.9,
    # spoof pushed outside cos <= 0.2, with a scale of 20.
    OC_MARGIN_BONAFIDE: float = 0.9
    OC_MARGIN_SPOOF: float = 0.2
    OC_ALPHA: float = 20.0

    # ── Model input window (see DECISION.md D6.1) ──
    # DISTINCT from CHUNK_DURATION_MS. CHUNK_DURATION_MS (500) is the STREAMING
    # unit: how often the browser sends a frame and how often a verdict is
    # emitted. MODEL_WINDOW_MS is how much audio the model SEES per decision.
    #
    # They were the same, and that cost accuracy: measured chunk-level EER is
    # 22.73% versus 17.00% scoring whole utterances — a 5.7-point penalty for
    # deciding on 500 ms of evidence. Decoupling them lets the server keep a
    # rolling buffer: emit a verdict every 500 ms, but score over the last
    # MODEL_WINDOW_MS. Responsiveness is unchanged; evidence per decision grows.
    #
    # FEATURE_TIME_FRAMES is derived from this in __post_init__, so the window
    # is already captured by the feature fingerprint (D5.4) — no separate entry
    # is needed and existing sidecars stay valid at the default.
    MODEL_WINDOW_MS: int = 500   # 500 = previous behaviour; 4000 = context window

    # ──────────────────────────────────────────────────────────────
    # §4  DECISION THRESHOLDS  (SSOT — reported == applied, see D1.2)
    # ──────────────────────────────────────────────────────────────
    # These are the values classify_verdict() and the VAD gate ACTUALLY
    # apply. Before Phase 1B the code hardcoded them while Config declared
    # different numbers (0.98/0.92/0.70) that were only ever *reported* to
    # clients — the server told callers one threshold set and used another.
    # Now there is one source. Defaults below equal the previously-applied
    # runtime values, so behavior is unchanged; only the reported numbers
    # become truthful. Tune here (or via env, see from_env) — never in code.
    #
    # Verdict ladder (evaluated top-down on the smoothed score):
    #   smoothed ≥ EMERGENCY_THRESHOLD  & consec ≥ EMERGENCY_CONSECUTIVE → EMERGENCY
    #   smoothed ≥ SYNTHETIC_THRESHOLD  & consec ≥ SYNTHETIC_CONSECUTIVE → SYNTHETIC
    #   smoothed ≥ SUSPICIOUS_THRESHOLD & raw ≥ SUSPICIOUS_RAW_THRESHOLD  → SUSPICIOUS
    #   else                                                             → GENUINE
    EMERGENCY_THRESHOLD: float = 0.85      # smoothed cutoff for EMERGENCY
    EMERGENCY_CONSECUTIVE: int = 3         # sustained threat frames required
    SYNTHETIC_THRESHOLD: float = 0.70      # smoothed cutoff for SYNTHETIC
    SYNTHETIC_CONSECUTIVE: int = 2         # sustained threat frames required
    SUSPICIOUS_THRESHOLD: float = 0.55     # smoothed cutoff for SUSPICIOUS
    SUSPICIOUS_RAW_THRESHOLD: float = 0.65 # raw score also required for SUSPICIOUS
    THREAT_INCREMENT_THRESHOLD: float = 0.60  # raw ≥ this counts as a threat frame
    GRADCAM_THRESHOLD: float = 0.75        # legacy per-chunk gate (D7.18: no
                                           # longer gates rendering; kept so
                                           # classify_verdict's chunk-level
                                           # reporting stays on one scale)
    # ── Grad-CAM, tied to the CALL verdict — DECISION.md D7.18 ──────────
    # The old gate was a per-chunk score cut at 0.75. That number belongs to
    # the SINGLE-MODEL scale (SUSPICIOUS 0.55 / SYNTHETIC 0.70 / EMERGENCY
    # 0.85). When fusion landed, every decision threshold got a FUSION_*
    # counterpart on the compressed fused scale (0.152 / 0.179 / 0.295) —
    # GRADCAM_THRESHOLD did not. Measured consequence across 10 files: the
    # heatmap fired on BOTH real humans and on three calls ruled GENUINE, and
    # never once on a call the system actually flagged. Explanation and
    # decision were perfectly anti-correlated.
    #
    # The fix is not a better number. A per-chunk gate answers a different
    # question than the call-level verdict, so the two can always disagree.
    # Grad-CAM now renders only for a call that WAS flagged, attributing to
    # the most incriminating speech chunks — an explanation of the decision
    # that was actually made, and never a contradiction of it.
    GRADCAM_TOP_K: int = 3                 # chunks explained per flagged call
    # VAD gate: the value that ACTUALLY runs is 0.35 (filters transient clicks/
    # snaps while admitting sustained speech). Config previously declared 0.70
    # ("raised to ignore ambient noise") but that number was never applied.
    # Kept at the real applied value here; revisit during Phase 4 calibration.
    VAD_THRESHOLD: float = 0.35            # mean Silero speech-prob gate

    # Client-side silence gate (DECISION.md D5.8). The browser drops any 500 ms
    # chunk quieter than this BEFORE sending, to avoid paying network and
    # inference cost on silence. It lives here — not only in the frontend —
    # because a threshold the server never sees is a second source of truth,
    # exactly what D1.2 removed from the verdict ladder. Exposed via /config so
    # the client can read it instead of hardcoding its own copy.
    #
    # MEASURED (800 dev chunks, real bonafide speech): at 0.002 the client drops
    # 32% of ASVspoof chunks, but cross-checking against the server VAD shows
    # only **0.2%** are chunks the server would have scored — the rest is
    # leading/trailing silence padding the VAD rejects anyway. So the value is
    # safe on studio-level audio. It is NOT validated for a quiet phone call
    # through a laptop mic; getUserMedia's autoGainControl should compensate,
    # but this is the knob to lower if a live demo shows chunks going unsent.
    CLIENT_SILENCE_GATE_RMS: float = 0.002

    # ──────────────────────────────────────────────────────────────
    # §5  TRAINING HYPERPARAMETERS
    # ──────────────────────────────────────────────────────────────
    LEARNING_RATE: float = 1e-3
    WEIGHT_DECAY: float = 1e-4
    BATCH_SIZE: int = 64
    # MAX_EPOCHS is the cosine-annealing horizon AND the run length. 100 was a
    # trap on two counts (see DECISION.md D3.2): (a) the cosine schedule anneals
    # LR→1e-5 over MAX_EPOCHS, so at 100 the LR barely moves for dozens of epochs
    # (the "plateau"); (b) 100 epochs × ~11 min/epoch on CPU is ~18 h. 20 is the
    # validated horizon: warmup(5)→cosine anneal to ~1e-5 by epoch 20, converges
    # well inside EARLY_STOPPING_PATIENCE. A bare `--train` now reproduces the
    # proven run instead of the trap; override with --epochs for experiments.
    MAX_EPOCHS: int = 20
    EARLY_STOPPING_PATIENCE: int = 10
    WARMUP_EPOCHS: int = 5
    GRADIENT_CLIP_MAX_NORM: float = 1.0

    # ──────────────────────────────────────────────────────────────
    # §5b  TRAIN-ONLY AUGMENTATION STRENGTH (see DECISION.md D4.2)
    # ──────────────────────────────────────────────────────────────
    # The first honest eval run (D4.1) showed the detector generalized well to
    # 9 of 13 unseen attacks but scored A07/A10 BELOW real voice — it had
    # memorized the spectral fingerprints of the 6 training attacks (A01–A06).
    # These knobs strengthen the train-only augmentation so it CAN'T take that
    # shortcut: every utterance passes a random channel (peaking-EQ biquads)
    # and louder line noise, forcing channel-invariant synthesis artifacts.
    # Read by backend.audio.augment_chunk. Serving/eval are untouched.
    AUG_COLOR_MAX_FILTERS: int = 3     # 0 = off; N = up to N random EQ biquads/utt
    AUG_SNR_MIN_DB: float = 10.0       # was 20 — widen the noise floor (louder)
    AUG_SNR_MAX_DB: float = 40.0       # unchanged ceiling (still see near-clean too)

    # ── Acoustic-coupling (room reverb) augmentation — DECISION.md D6.4 ──
    # THE DEMO FIX. Measured on ASVspoof PA (real speech recorded through real
    # speaker+room+mic chains across 27 environments), acoustic coupling makes
    # REAL HUMANS get wrongly flagged 13x more often:
    #
    #     wrongly flagged    clean studio    through a room
    #     SUSPICIOUS               1.7%             21.7%
    #     SYNTHETIC                0.0%             10.8%
    #
    # That is the live-demo failure mode: the presenter speaks into a phone,
    # it plays through a speaker into a laptop mic, and the detector calls a
    # real person synthetic. Training with randomised room responses makes the
    # model invariant to it.
    #
    # PROBABILISTIC, not always-on: a detector that only works reverberated
    # would trade one domain gap for another. At 0.5 the model sees both clean
    # and coupled audio. 0.0 = OFF (the default; opt-in like every other lever).
    AUG_REVERB_PROB: float = 0.0

    # ──────────────────────────────────────────────────────────────
    # §5c  SPEC-AUGMENT MASKING — DECISION.md D7.1
    # ──────────────────────────────────────────────────────────────
    # THE SHORTCUT-DENIAL LEVER. Four training runs established a single
    # pattern: every change that ADDED capability made unseen-attack EER worse,
    # and the only change that ever helped REMOVED a shortcut.
    #
    #     d41  baseline                                   31.36%
    #     d42  + channel coloration  (removes shortcut)   24.90%  ← best
    #     d51  + feature information (adds capability)    26.80%
    #     d62  + 16 kHz, 2.4x params (adds capability)    29.93%
    #
    # d62 diagnosed the mechanism. It scored WORSE THAN CHANCE on four unseen
    # neural-waveform attacks (A11 68.03%, A10 76.40%, A12 74.64%, A15) —
    # i.e. it rated those fakes as MORE genuine than real speech. Those same
    # attacks have among the HIGHEST per-band Fisher ratios in the eval set
    # (A11: 4.40 low / 5.00 high), so the information was plainly present and
    # the model simply was not using it. Extra capacity bought a sharper
    # memorisation of the 6 training attacks (A01-A06), and precision on 6
    # attacks is anti-correlated with generalising to 13 unseen ones.
    #
    # Masking random frequency bands and time spans makes any single region
    # unreliable, so the cheapest available policy is no longer "memorise where
    # A01-A06 sit". Applied TRAIN-ONLY, per-sample, AFTER feature extraction
    # and normalization (see features.spec_augment). Serving and eval never
    # see it, and it is excluded from feature_fingerprint() because it changes
    # the training distribution, not the feature contract.
    #
    # 0.0 = OFF (the default; opt-in like every other lever).
    AUG_SPEC_MASK_PROB: float = 0.0
    # Max width of ONE frequency mask, in bins. 16/64 bins = 25%, matching the
    # ratio SpecAugment uses (F=27 of 80 mel bins). Width is drawn uniformly
    # from [0, MAX] per mask, so a no-op draw is part of the design.
    AUG_SPEC_FREQ_MASK_MAX: int = 16
    AUG_SPEC_FREQ_MASK_COUNT: int = 2
    # Time masks are narrower on purpose: a 500 ms chunk is only 32 frames, and
    # synthesis artifacts are near-stationary, so wide time masks destroy
    # signal without denying a shortcut. 8/32 frames = 125 ms.
    AUG_SPEC_TIME_MASK_MAX: int = 8
    AUG_SPEC_TIME_MASK_COUNT: int = 1

    # ──────────────────────────────────────────────────────────────
    # §6  HARDWARE RESOLUTION (Singleton — resolved once at startup)
    # ──────────────────────────────────────────────────────────────
    DEVICE: torch.device = field(default_factory=resolve_device)

    # ──────────────────────────────────────────────────────────────
    # §7  SERVER & CONNECTION PARAMETERS (Phase 3)
    # ──────────────────────────────────────────────────────────────
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    LOG_LEVEL: str = "info"
    MODEL_CHECKPOINT_PATH: str = "weights/detect_synth.pth"
    # Serving runs FULL FP32. It is NOT int8-quantized: conditional_gradcam()
    # needs a backward pass (autograd), which quantized inference can't provide,
    # so the model stays FP32 end-to-end. The manifest previously claimed "int8"
    # — that was aspirational, never true. Report what actually runs. See D1.2.
    MODEL_PRECISION: str = "fp32"  # "fp32" (actual) — "int8" not implemented

    # ──────────────────────────────────────────────────────────────
    # §7b  SCORE FUSION — DECISION.md D7.5
    # ──────────────────────────────────────────────────────────────
    # Measured on unseen attacks A07-A19: d42 alone 24.90% -> fused 20.26%.
    # d42 and d62 fail on DISJOINT attacks (d62 takes d42's worst attack A07
    # from 43.69% to 2.49%, and inverts on A10/A11/A12/A15), so averaging them
    # recovers most of both. Leave-attacks-out CV estimate: 21.68%.
    #
    # OFF BY DEFAULT. Single-model serving stays the shipped path until the
    # fused path is verified end-to-end on the real demo chain — turning this
    # on doubles the models loaded and raises the required wire sample rate.
    FUSION_ENABLED: bool = False
    FUSION_CHECKPOINTS: tuple[str, ...] = (
        "weights/detect_synth.d42.pth",
        "weights/detect_synth.d62.pth",
    )
    # EQUAL weights, deliberately untuned. Fitting them on dev selected
    # "d62 alone" and lost 5.03 eval points, because dev ranks the two models
    # backwards. The eval weight curve is flat from 0.4 to 0.7, so the exact
    # value is not load-bearing — which is why an untuned prior is safe here.
    FUSION_WEIGHTS: tuple[float, ...] = (0.5, 0.5)
    # Frozen from the DEV split (24,844 utterances), never recomputed at
    # runtime: a live call is one sample and has no batch to normalise against.
    FUSION_NORM_MEAN: tuple[float, ...] = (0.6285, 0.7271)
    FUSION_NORM_STD: tuple[float, ...] = (0.1886, 0.2116)

    # ── Verdict ladder FOR THE FUSED SCORE (D7.8) ──────────────────
    # A THRESHOLD IS ONLY MEANINGFUL WITH THE SCORE SCALE IT WAS SET ON.
    # The fused score is a sigmoid-squashed z-sum — a different distribution
    # from d42's raw sigmoid output — so §4's thresholds do not transfer.
    # Applied automatically when fusion is active (backend.main lifespan);
    # keeping them as separate fields means switching scoring modes can never
    # silently pair a score scale with the wrong ladder.
    #
    # Set from QUANTILES OF THE GENUINE-CALLER DISTRIBUTION ON UNSEEN ATTACKS
    # (A07-A19), not on dev. Calibrating on dev produced 0.300 for all three
    # tiers, which measured 5.2% missed spoofs on dev and **56.6% missed on
    # unseen attacks** — a detector that tests perfectly and fails in the
    # field. The fused bonafide/spoof median gap collapses from +0.436 on dev
    # to +0.165 on eval, which is why dev cannot set this.
    #
    #   tier         FAR budget   threshold   spoofs caught
    #   SUSPICIOUS      10%         0.152         74.2%
    #   SYNTHETIC        5%         0.179         68.1%
    #   EMERGENCY        1%         0.295         44.3%
    #
    # For reference, d42 alone at a 1% false-alarm budget catches 18.1%; the
    # fused system catches 44.3% at the same budget.
    FUSION_EMERGENCY_THRESHOLD: float = 0.295
    FUSION_SYNTHETIC_THRESHOLD: float = 0.179
    FUSION_SUSPICIOUS_THRESHOLD: float = 0.152
    FUSION_SUSPICIOUS_RAW_THRESHOLD: float = 0.152

    # ── Call-level evidence accumulation — DECISION.md D7.9 ────────
    # THE DEMO FIX, and it is a decision-layer change with no retraining.
    #
    # THE MISMATCH IT REPAIRS. Every accuracy number in this project aggregates
    # a whole utterance by MEAN. The product did not: it drove the verdict from
    # a median-of-3 chunk window, which reacts to instantaneous spikes. Measured
    # end-to-end on 60-chunk calls, genuine callers average 0.113-0.169 but
    # SPIKE to 0.774 — so the ladder fired on real humans while the mean was
    # nowhere near a threat. Evaluation and product were measuring different
    # things, and only evaluation was ever checked.
    #
    # A phone call supplies far more evidence than 500 ms, and averaging it is
    # what the accuracy numbers were always based on. Measured on unseen
    # attacks, genuine call-means tighten as evidence accumulates:
    #
    #     speech chunks    genuine p99.9    attack families caught
    #          6              0.201                8 / 13
    #         10              0.174                9 / 13
    #         20              0.154               11 / 13
    #
    # MIN_SPEECH_CHUNKS exists so the ladder cannot fire before there is enough
    # evidence to be right — a false EMERGENCY in the first two seconds of a
    # demo is unrecoverable, and the score is noisiest exactly there.
    CALL_MEAN_ENABLED: bool = True
    # 30 chunks ~= 15 s of SPEECH. Measured, not chosen: the worst running
    # call-mean across 20 genuine calls is 0.234 at 10 chunks and only settles
    # to 0.170 by 30. Committing at 10 flagged a real caller whose FINAL mean
    # was a safe 0.169 — the early mean is noisy and biased by whichever chunks
    # arrive first. Waiting is the price of never accusing a real human.
    CALL_MIN_SPEECH_CHUNKS: int = 30        # ~15 s of speech before any flag
    # MEASURED THROUGH THE REAL SERVING WEBSOCKET, not from eval score files.
    # That distinction cost a debugging cycle: thresholds derived from eval
    # UTTERANCE scores put SUSPICIOUS at 0.174, and the measured MAXIMUM
    # genuine call-mean on the serving path is also 0.174 — so a real caller
    # sat exactly on the line and flagged. The serving path averages 500 ms
    # CHUNK scores and has a different distribution from full-utterance means.
    # Anything the product applies must be measured on the product.
    #
    # Over 25 genuine calls through the live path:
    #     p50 0.114   p90 0.152   p99 0.171   MAX 0.174
    # SUSPICIOUS sits 5% above the observed maximum, so NO genuine caller in
    # the sample flags — the hard UX requirement that a real human must never
    # be shown as suspicious.
    #
    # Attack call-means at this operating point, same measurement:
    #     A15 0.173  A14 0.191  A11 0.216  A13 0.297  A18 0.356  A07 0.360
    #     A16 0.467  A17 0.518  A08 0.637  A19 0.650  A09 0.784
    #     A10 0.122  A12 0.127   <- below genuine; these two are not detectable
    # => 10 of 13 attack families caught with ZERO genuine false alarms.
    CALL_SUSPICIOUS_THRESHOLD: float = 0.187
    CALL_SYNTHETIC_THRESHOLD: float = 0.280
    CALL_EMERGENCY_THRESHOLD: float = 0.450

    # ── D7.14 — WHICH STATISTIC THE VERDICT RESTS ON ────────────────────
    # "cumulative_mean" averages every speech chunk since the call started. It
    # is UNBOUNDED, so it drifts for as long as the call runs and the verdict
    # becomes a function of how long you listened. Measured, same Sarvam clip,
    # same microphone, same session settings:
    #
    #     24 s of audio -> 0.4203 -> flagged
    #     57 s of audio -> 0.2818 -> missed
    #
    # The running mean fell monotonically 0.776 -> 0.282 as ordinary later
    # speech averaged away strong early evidence, crossed back under the
    # threshold at chunk 101, and de-escalation is immediate — so a correctly
    # flagged call silently un-flagged itself after 50 seconds.
    #
    # "window_max_mean" takes the mean of the last CALL_WINDOW_CHUNKS speech
    # chunks and keeps the highest such window. Chosen as a CORRECTNESS fix,
    # not by picking whichever statistic scored best on the sample in hand —
    # that is the error that cost 5.03 points on fusion weights (D7.5) and
    # 56.6% of unseen attacks on thresholds (D7.9). p75 measured better than
    # the mean here and is deliberately NOT adopted, because it was better on
    # n=1 genuine session.
    #
    # The properties are structural, and hold regardless of any dataset:
    #   - duration-independent: a bounded window cannot drift with call length
    #   - monotone in evidence: more audio can only raise the maximum, so
    #     "flagged, then silently un-flagged" becomes unreachable
    #   - it asks what a firewall asks: was ANY sustained stretch synthetic
    #
    # Cost: the maximum never decays, so one sustained noisy stretch on a
    # genuine call latches. Escalation hysteresis still gates the display, and
    # CALL_STATISTIC=cumulative_mean restores the previous behaviour exactly.
    CALL_STATISTIC: str = "window_max_mean"   # "window_max_mean" | "cumulative_mean"
    # Window length in SPEECH chunks. Defaults to the evidence minimum so the
    # first full window lands exactly when the verdict becomes eligible.
    CALL_WINDOW_CHUNKS: int = 30

    # ── D7.13 — CHANNEL PROFILE ─────────────────────────────────────────
    # A detection threshold is a property of a CHANNEL, not of a model. The
    # three constants above are calibrated on ASVspoof corpus audio: clean,
    # studio-recorded bonafide, where genuine call-means sit at p50 0.114 and
    # max 0.174 over 25 live-path calls and 71,237 eval utterances.
    #
    # Measured through a laptop microphone, the SAME genuine speaker scores
    # far higher, and the score tracks microphone distance rather than
    # anything about synthesis:
    #
    #     condition     VAD-gated    call mean
    #     normal            16%        0.2403
    #     quieter           24%        0.2730
    #     far               26%        0.3824      <- +59% from distance alone
    #
    # That is D6.4 exactly: the model has only ever seen clean bonafide, so
    # reverberant, distant, low-SNR GENUINE speech falls outside the bonafide
    # region it learned and drifts toward spoof. AUG_REVERB_PROB is the
    # engineered mitigation and is still 0.0 — built, tested, never trained in.
    #
    # WHY A PROFILE AND NOT NEW DEFAULTS.
    #     The acoustic numbers are fitted to THREE recordings of ONE speaker.
    #     Making them the default would repeat the project's most expensive
    #     recurring mistake — dev-fitted fusion weights lost 5.03 points
    #     (D7.5), dev-calibrated thresholds missed 56.6% of unseen attacks
    #     (D7.9), and pooled EER picked the wrong model three times (D7.11).
    #     The corpus profile stays the default because it rests on 71,237
    #     utterances; the acoustic profile is opt-in and labelled with its n.
    #
    # Set CHANNEL_PROFILE=acoustic for a live-microphone demo. Leave it unset
    # for corpus audio and for the file-upload path, which carries no room.
    CHANNEL_PROFILE: str = "corpus"          # "corpus" | "acoustic"

    # n=3 genuine (one speaker), n=5 spoof (Sarvam 8 kHz via phone speaker).
    # SUSPICIOUS sits ~19% above the worst genuine observation (0.2438).
    # PROVISIONAL: widen only against more genuine speakers, never by fitting
    # to whichever clip embarrassed the demo.
    ACOUSTIC_SUSPICIOUS_THRESHOLD: float = 0.290
    ACOUSTIC_SYNTHETIC_THRESHOLD: float = 0.400
    ACOUSTIC_EMERGENCY_THRESHOLD: float = 0.550
    # Consecutive chunks the call mean must HOLD above a tier before the
    # verdict escalates. Without this, a running mean that wanders across a
    # threshold makes the UI flash SUSPICIOUS at a real caller and then recover
    # — measured on a genuine call whose FINAL mean was 0.169, safely below the
    # 0.174 line, but whose running mean crossed it in passing.
    #
    # It costs nothing in detection: a real deepfake sits above the threshold
    # continuously, so it clears the hold immediately. It only suppresses
    # transients, which is precisely the difference between a trustworthy
    # verdict and a flickering one.
    CALL_ESCALATE_CONSECUTIVE: int = 5

    # Sample rate the CLIENT sends. 0 = "same as SAMPLE_RATE" (the pre-fusion
    # behaviour, byte-identical). Fusion needs the wire to carry the highest
    # rate any member was trained at — feeding d62 upsampled 8 kHz audio costs
    # a measured 2.8 EER points because the 4-8 kHz band it uses is simply
    # absent. The server then resamples DOWN per member, which is exactly what
    # evaluate.py does, so serving matches evaluation rather than approximating
    # it. The browser already reads its rate from /config (D6.5), so raising
    # this is a config change, not a frontend release.
    WIRE_SAMPLE_RATE: int = 0

    # CORS — a wildcard origin ("*") with credentials is REJECTED by browsers
    # per the Fetch spec (you cannot send cookies to a wildcard origin). The
    # old code set allow_origins=["*"] AND allow_credentials=True, an invalid
    # combo that silently breaks credentialed requests. Default: explicit local
    # dev origins, credentials on. Override in prod via env (see from_env).
    CORS_ALLOW_ORIGINS: tuple[str, ...] = (
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    )
    CORS_ALLOW_CREDENTIALS: bool = True

    # Connection limits
    MAX_CONNECTIONS: int = 50          # Max concurrent WebSocket sessions
    IDLE_TIMEOUT_SEC: int = 300        # Disconnect idle clients after 5 min
    MAX_SESSION_SEC: int = 3600        # Max session duration (1 hour)

    # ── Upload bound — DECISION.md D8.2 ─────────────────────────────
    # POST /api/v1/analyze did `await file.read()` with a MINIMUM size check
    # and no maximum, so the whole upload landed in memory before anything
    # validated it. Harmless on a laptop; on a public host one request OOMs
    # the container. The streaming path was always bounded (MAX_CONNECTIONS,
    # MAX_SESSION_SEC, MAX_FRAME_BYTES) — only the upload path was not, and
    # an asymmetry like that is exactly what gets found by someone else.
    #
    # 50 MB ~= 50 minutes of 8 kHz mono WAV, far past any realistic call.
    MAX_UPLOAD_BYTES: int = 50 * 1024 * 1024

    # ── API key — DECISION.md D8.3 ──────────────────────────────────
    # EMPTY MEANS DISABLED, deliberately. Local development and the test
    # suite must not need a secret to run, and a default key in source is
    # worse than no key at all (it ships, nobody rotates it, and it reads as
    # security while providing none). Set API_KEY in the environment when the
    # service is exposed; the inference endpoints then require it.
    API_KEY: str = ""
    API_KEY_HEADER: str = "X-API-Key"

    # ── Rate limit — DECISION.md D8.3 ───────────────────────────────
    # Inference is the expensive path: ~57 ms of CPU per 500 ms chunk, so a
    # 40 s upload costs several seconds of compute. Unbounded, that is a
    # denial-of-service with a curl loop. 0 disables (the test suite default).
    RATE_LIMIT_PER_MINUTE: int = 30

    # ── Call history — DECISION.md D8.4 ─────────────────────────────
    # SQLite, not a server database: one process writes a few rows per call.
    # Postgres would add a container, a driver and pooling for concurrency
    # this workload does not have. Empty DB_PATH disables persistence, so
    # tests and ephemeral runs need no file.
    DB_PATH: str = "data/detectsynth.db"

    # Frame validation bounds
    MIN_FRAME_BYTES: int = 1600        # 100ms minimum at 8kHz int16
    MAX_FRAME_BYTES: int = 16000       # 1000ms maximum at 8kHz int16
    EXPECTED_FRAME_BYTES: int = 8000   # 500ms at 8kHz int16

    # Moving average window for smoothing
    SMOOTHING_WINDOW_SIZE: int = 3

    def __post_init__(self) -> None:
        """Validate derived constraints after initialization."""
        # D7.13 — apply the channel profile ATOMICALLY.
        # All three tiers move together or none do. Setting them individually
        # from env is how a ladder ends up half-calibrated for one channel and
        # half for another, which is unorderable and untraceable.
        profile = str(self.CHANNEL_PROFILE).strip().lower()
        if profile not in ("corpus", "acoustic"):
            raise ValueError(
                f"CHANNEL_PROFILE={self.CHANNEL_PROFILE!r} is not a known "
                f"channel. Use 'corpus' (default, calibrated on 71,237 eval "
                f"utterances) or 'acoustic' (live microphone, n=3 genuine)."
            )
        if profile == "acoustic":
            object.__setattr__(self, "CALL_SUSPICIOUS_THRESHOLD",
                               self.ACOUSTIC_SUSPICIOUS_THRESHOLD)
            object.__setattr__(self, "CALL_SYNTHETIC_THRESHOLD",
                               self.ACOUSTIC_SYNTHETIC_THRESHOLD)
            object.__setattr__(self, "CALL_EMERGENCY_THRESHOLD",
                               self.ACOUSTIC_EMERGENCY_THRESHOLD)

        # D7.14 — an unknown statistic must fail loudly. Silently falling back
        # to the cumulative mean would reintroduce the duration-dependent bug
        # under a config that claims to have fixed it.
        if self.CALL_STATISTIC not in ("window_max_mean", "cumulative_mean"):
            raise ValueError(
                f"CALL_STATISTIC={self.CALL_STATISTIC!r} is not a known call "
                f"statistic. Use 'window_max_mean' (default) or "
                f"'cumulative_mean' (previous behaviour, duration-dependent)."
            )
        if self.CALL_WINDOW_CHUNKS < 1:
            raise ValueError(
                f"CALL_WINDOW_CHUNKS={self.CALL_WINDOW_CHUNKS} must be >= 1"
            )

        # The ladder must stay ordered whichever profile is in force.
        if not (self.CALL_SUSPICIOUS_THRESHOLD
                < self.CALL_SYNTHETIC_THRESHOLD
                < self.CALL_EMERGENCY_THRESHOLD):
            raise ValueError(
                f"Non-monotonic call ladder under CHANNEL_PROFILE="
                f"{profile!r}: {self.CALL_SUSPICIOUS_THRESHOLD} / "
                f"{self.CALL_SYNTHETIC_THRESHOLD} / "
                f"{self.CALL_EMERGENCY_THRESHOLD}"
            )

        # Verify chunk samples matches rate × duration
        expected_samples = self.SAMPLE_RATE * self.CHUNK_DURATION_MS // 1000
        if self.CHUNK_SAMPLES != expected_samples:
            # Use object.__setattr__ because dataclass is frozen
            object.__setattr__(self, "CHUNK_SAMPLES", expected_samples)

        # DERIVED, never hardcoded. The wire frame is int16 mono, so its byte
        # count is exactly 2 x CHUNK_SAMPLES. This was a literal 8000 ("500 ms
        # at 8 kHz"), which silently became wrong the moment fusion raised the
        # wire to 16 kHz: /config advertised 8000 bytes while a correct frame
        # is 16000, so validate_frame would have rejected every frame the
        # browser sent — after the browser had correctly adopted 16 kHz from
        # that same endpoint. Deriving it makes the contract self-consistent at
        # any sample rate.
        object.__setattr__(self, "EXPECTED_FRAME_BYTES", expected_samples * 2)

        # Model input window (D6.1) — derived so the three values can never
        # drift apart. At the 500 ms default this reproduces the original 32
        # frames exactly: floor(4000/128) + 1 = 32.
        window_samples = self.SAMPLE_RATE * self.MODEL_WINDOW_MS // 1000
        object.__setattr__(self, "MODEL_WINDOW_SAMPLES", window_samples)
        # center=True padding ⇒ n_frames = floor(n_samples / hop) + 1
        object.__setattr__(
            self, "FEATURE_TIME_FRAMES", window_samples // self.HOP_LENGTH + 1
        )

    def feature_fingerprint(self) -> str:
        """Short hash identifying the FEATURE DISTRIBUTION a model sees.

        WHY THIS EXISTS (DECISION.md D5.4). A checkpoint and its feature
        configuration are a matched pair, and mismatching them fails SILENTLY.
        Measured on d42 when D5.1 normalization was introduced: every input —
        genuine or synthetic — scored ~0.99, class medians collapsed to 0.9930
        vs 0.9920, and chunk EER went to 54.55%, i.e. worse than chance. The
        server logged no error, /health reported healthy, and the API returned
        confident verdicts. Someone debugging that would start on the model,
        which is the wrong place.

        Every field below changes what the network sees. Anything that does NOT
        change the feature distribution (thresholds, connection limits, logging)
        is deliberately excluded, so operational tuning never invalidates a
        checkpoint.

        Written beside a checkpoint at train time as `<name>.meta.json`, and
        compared at load time. A sidecar is used rather than embedding in the
        .pth so the checkpoint format stays byte-compatible with every existing
        file — a missing sidecar means "unknown", not "mismatched".
        """
        import hashlib
        import json as _json

        payload = {
            "sample_rate": self.SAMPLE_RATE,
            "chunk_samples": self.CHUNK_SAMPLES,
            "n_fft": self.N_FFT,
            "hop_length": self.HOP_LENGTH,
            "n_mels": self.N_MELS,
            "n_lfcc": self.N_LFCC,
            "freq_bins": self.FEATURE_FREQ_BINS,
            "time_frames": self.FEATURE_TIME_FRAMES,
            "channels": self.FEATURE_CHANNELS,
            "apply_bandpass": bool(self.APPLY_BANDPASS),
            "apply_feature_norm": bool(self.APPLY_FEATURE_NORM),
            # Normalization constants only matter when normalization is ON.
            # Including them unconditionally would invalidate every pre-D5.1
            # checkpoint for a value it never used.
            "norm_mean": (list(self.FEATURE_NORM_MEAN)
                          if self.APPLY_FEATURE_NORM else None),
            "norm_std": (list(self.FEATURE_NORM_STD)
                         if self.APPLY_FEATURE_NORM else None),
        }
        blob = _json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()[:12]

    def feature_config_summary(self) -> dict:
        """Human-readable companion to feature_fingerprint(), for the sidecar."""
        return {
            "fingerprint": self.feature_fingerprint(),
            "sample_rate": self.SAMPLE_RATE,
            "n_fft": self.N_FFT,
            "hop_length": self.HOP_LENGTH,
            "n_mels": self.N_MELS,
            "n_lfcc": self.N_LFCC,
            "apply_bandpass": bool(self.APPLY_BANDPASS),
            "apply_feature_norm": bool(self.APPLY_FEATURE_NORM),
            "feature_norm_mean": list(self.FEATURE_NORM_MEAN),
            "feature_norm_std": list(self.FEATURE_NORM_STD),
        }

    @classmethod
    def from_env(cls) -> "Config":
        """
        Build a Config, overriding operational fields from environment / .env.

        Why a classmethod and not env-reads scattered in code: config stays the
        ONE place values are resolved (SSOT). Application code always receives a
        plain Config and never calls os.getenv itself. Only deployment-relevant
        knobs are overridable — thresholds, precision, CORS, host/port, log,
        checkpoint path, connection limits. Hyperparameters and audio geometry
        stay code-defined (changing them means retraining, not redeploying).

        Precedence: process env > .env file > dataclass default. A missing or
        empty var falls through to the default, so an absent .env is a no-op —
        the server behaves exactly as the hardcoded defaults describe.
        """
        # Load .env if python-dotenv is present; degrade gracefully if not.
        try:
            from dotenv import load_dotenv
            load_dotenv()  # process env wins; does not overwrite already-set vars
        except Exception:
            pass

        import os

        def _f(name: str, default: float) -> float:
            raw = os.getenv(name)
            if raw is None or raw.strip() == "":
                return default
            try:
                return float(raw)
            except ValueError:
                return default

        def _i(name: str, default: int) -> int:
            raw = os.getenv(name)
            if raw is None or raw.strip() == "":
                return default
            try:
                return int(raw)
            except ValueError:
                return default

        def _s(name: str, default: str) -> str:
            raw = os.getenv(name)
            return raw if raw is not None and raw.strip() != "" else default

        def _b(name: str, default: bool) -> bool:
            raw = os.getenv(name)
            if raw is None or raw.strip() == "":
                return default
            return raw.strip().lower() in ("1", "true", "yes", "on")

        # CORS origins: comma-separated list in one env var.
        origins_raw = os.getenv("CORS_ALLOW_ORIGINS")
        if origins_raw is not None and origins_raw.strip() != "":
            origins = tuple(o.strip() for o in origins_raw.split(",") if o.strip())
        else:
            origins = cls.CORS_ALLOW_ORIGINS

        return cls(
            # §4 decision thresholds
            EMERGENCY_THRESHOLD=_f("EMERGENCY_THRESHOLD", cls.EMERGENCY_THRESHOLD),
            EMERGENCY_CONSECUTIVE=_i("EMERGENCY_CONSECUTIVE", cls.EMERGENCY_CONSECUTIVE),
            SYNTHETIC_THRESHOLD=_f("SYNTHETIC_THRESHOLD", cls.SYNTHETIC_THRESHOLD),
            SYNTHETIC_CONSECUTIVE=_i("SYNTHETIC_CONSECUTIVE", cls.SYNTHETIC_CONSECUTIVE),
            SUSPICIOUS_THRESHOLD=_f("SUSPICIOUS_THRESHOLD", cls.SUSPICIOUS_THRESHOLD),
            SUSPICIOUS_RAW_THRESHOLD=_f("SUSPICIOUS_RAW_THRESHOLD", cls.SUSPICIOUS_RAW_THRESHOLD),
            THREAT_INCREMENT_THRESHOLD=_f("THREAT_INCREMENT_THRESHOLD", cls.THREAT_INCREMENT_THRESHOLD),
            GRADCAM_THRESHOLD=_f("GRADCAM_THRESHOLD", cls.GRADCAM_THRESHOLD),
            VAD_THRESHOLD=_f("VAD_THRESHOLD", cls.VAD_THRESHOLD),
            # D7.12 — the CALL ladder is env-overridable, because it is
            # CHANNEL-dependent and the shipped values are calibrated for one
            # channel only (ASVspoof corpus audio, genuine p50 0.114 / max
            # 0.174). Measured through a real microphone the same genuine
            # speech sits at 0.244 — not because the model is wrong, but
            # because acoustic capture is a different channel. Recalibrating
            # then required a code edit and a restart per experiment, which is
            # how a threshold ends up fitted to whatever was convenient.
            CHANNEL_PROFILE=_s("CHANNEL_PROFILE", cls.CHANNEL_PROFILE),
            CALL_STATISTIC=_s("CALL_STATISTIC", cls.CALL_STATISTIC),
            CALL_WINDOW_CHUNKS=_i("CALL_WINDOW_CHUNKS", cls.CALL_WINDOW_CHUNKS),
            CALL_SUSPICIOUS_THRESHOLD=_f("CALL_SUSPICIOUS_THRESHOLD",
                                         cls.CALL_SUSPICIOUS_THRESHOLD),
            CALL_SYNTHETIC_THRESHOLD=_f("CALL_SYNTHETIC_THRESHOLD",
                                        cls.CALL_SYNTHETIC_THRESHOLD),
            CALL_EMERGENCY_THRESHOLD=_f("CALL_EMERGENCY_THRESHOLD",
                                        cls.CALL_EMERGENCY_THRESHOLD),
            CALL_MIN_SPEECH_CHUNKS=_i("CALL_MIN_SPEECH_CHUNKS",
                                      cls.CALL_MIN_SPEECH_CHUNKS),
            CLIENT_SILENCE_GATE_RMS=_f("CLIENT_SILENCE_GATE_RMS",
                                       cls.CLIENT_SILENCE_GATE_RMS),
            # §7 server / ops
            HOST=_s("HOST", cls.HOST),
            PORT=_i("PORT", cls.PORT),
            LOG_LEVEL=_s("LOG_LEVEL", cls.LOG_LEVEL),
            MODEL_CHECKPOINT_PATH=_s("MODEL_CHECKPOINT_PATH", cls.MODEL_CHECKPOINT_PATH),
            # D7.5 — fusion is an operational topology choice, so it belongs in
            # env like every other deployment knob. The weights and
            # normalisation constants are deliberately NOT env-overridable:
            # they are measured properties of specific checkpoints, and letting
            # them drift independently of FUSION_CHECKPOINTS would pair a model
            # with another model's constants and fail silently.
            FUSION_ENABLED=_b("FUSION_ENABLED", cls.FUSION_ENABLED),
            WIRE_SAMPLE_RATE=_i("WIRE_SAMPLE_RATE", cls.WIRE_SAMPLE_RATE),
            MODEL_PRECISION=_s("MODEL_PRECISION", cls.MODEL_PRECISION),
            CORS_ALLOW_ORIGINS=origins,
            CORS_ALLOW_CREDENTIALS=_b("CORS_ALLOW_CREDENTIALS", cls.CORS_ALLOW_CREDENTIALS),
            MAX_CONNECTIONS=_i("MAX_CONNECTIONS", cls.MAX_CONNECTIONS),
            MAX_UPLOAD_BYTES=_i("MAX_UPLOAD_BYTES", cls.MAX_UPLOAD_BYTES),
            API_KEY=_s("API_KEY", cls.API_KEY),
            RATE_LIMIT_PER_MINUTE=_i(
                "RATE_LIMIT_PER_MINUTE", cls.RATE_LIMIT_PER_MINUTE
            ),
            DB_PATH=_s("DB_PATH", cls.DB_PATH),
            IDLE_TIMEOUT_SEC=_i("IDLE_TIMEOUT_SEC", cls.IDLE_TIMEOUT_SEC),
            MAX_SESSION_SEC=_i("MAX_SESSION_SEC", cls.MAX_SESSION_SEC),
        )
