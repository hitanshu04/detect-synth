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

    # Canonical preprocessing (backend/audio.py). DEFAULT-OFF: an 8kHz
    # downsample already band-limits at 4kHz Nyquist; a hard 300–3400Hz
    # bandpass would discard high-freq vocoder artifacts the detector needs.
    # Kept as a knob for Phase 4 measurement. See DECISION.md D1.1.
    APPLY_BANDPASS: bool = False

    # ──────────────────────────────────────────────────────────────
    # §3  NEURAL ARCHITECTURE PARAMETERS
    # ──────────────────────────────────────────────────────────────
    CNN_OUTPUT_CHANNELS: int = 256   # EfficientNet-B0 spatial feature depth
    TCN_CHANNELS: int = 128          # TCN internal channel width
    TCN_KERNEL_SIZE: int = 3         # Causal convolution kernel size
    TCN_NUM_BLOCKS: int = 3          # Number of residual TCN blocks
    TCN_DILATIONS: tuple[int, ...] = (1, 2, 4)  # Exponential dilation factors
    CLASSIFIER_HIDDEN: int = 64     # FC hidden layer before sigmoid
    DROPOUT_RATE: float = 0.3        # Dropout probability in classifier head

    # ──────────────────────────────────────────────────────────────
    # §4  DECISION THRESHOLDS
    # ──────────────────────────────────────────────────────────────
    EMERGENCY_THRESHOLD: float = 0.98    # Short-circuit immediate alert
    SYNTHETIC_THRESHOLD: float = 0.92    # Calibrated to ASVspoof decision boundary
    GRADCAM_THRESHOLD: float = 0.75      # Grad-CAM explainability threshold (0.75)
    VAD_THRESHOLD: float = 0.70          # Silero VAD speech detection (raised to ignore ambient noise)

    # ──────────────────────────────────────────────────────────────
    # §5  TRAINING HYPERPARAMETERS
    # ──────────────────────────────────────────────────────────────
    LEARNING_RATE: float = 1e-3
    WEIGHT_DECAY: float = 1e-4
    BATCH_SIZE: int = 64
    MAX_EPOCHS: int = 100
    EARLY_STOPPING_PATIENCE: int = 10
    WARMUP_EPOCHS: int = 5
    GRADIENT_CLIP_MAX_NORM: float = 1.0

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
    MODEL_PRECISION: str = "int8"  # "fp32" or "int8"

    # Connection limits
    MAX_CONNECTIONS: int = 50          # Max concurrent WebSocket sessions
    IDLE_TIMEOUT_SEC: int = 300        # Disconnect idle clients after 5 min
    MAX_SESSION_SEC: int = 3600        # Max session duration (1 hour)

    # Frame validation bounds
    MIN_FRAME_BYTES: int = 1600        # 100ms minimum at 8kHz int16
    MAX_FRAME_BYTES: int = 16000       # 1000ms maximum at 8kHz int16
    EXPECTED_FRAME_BYTES: int = 8000   # 500ms at 8kHz int16

    # Moving average window for smoothing
    SMOOTHING_WINDOW_SIZE: int = 3

    def __post_init__(self) -> None:
        """Validate derived constraints after initialization."""
        # Verify chunk samples matches rate × duration
        expected_samples = self.SAMPLE_RATE * self.CHUNK_DURATION_MS // 1000
        if self.CHUNK_SAMPLES != expected_samples:
            # Use object.__setattr__ because dataclass is frozen
            object.__setattr__(self, "CHUNK_SAMPLES", expected_samples)
