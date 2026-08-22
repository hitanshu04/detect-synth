"""
Detect-Synth — Training Pipeline

Real training loop for the DetectSynthNet (LFCC-LCNN) classifier on the
ASVspoof 2019 LA (Logical Access) corpus. Fits on train, selects on dev,
and leaves eval untouched (quarantined) for an honest final number.

Execution Modes:
    1. Dry-Run (instant pipeline verification, no dataset needed):
       python -m backend.train --dry-run
       → Synthetic waveforms in RAM, 2 micro-epochs, verifies loss decreases
         and the whole path runs end-to-end. ~5 seconds.

    2. Full Training (real ASVspoof 2019 LA dataset):
       python -m backend.train --train --data-dir /path/to/LA
       → Loads train + dev FLAC, class-balanced sampling, telephony
         augmentation, AdamW + cosine LR, early-stops on dev EER, saves FP32.
       (Add --limit N for a fast real-data smoke test on N samples/split.)

Class imbalance (~10% bonafide across all LA splits):
    EER itself is PRIOR-INDEPENDENT (FAR and FRR are per-class rates), so the
    reported metric is not biased by the 9:1 spoof majority. But BCE *training*
    gradients would be dominated by the majority class, starving the bonafide
    signal. We therefore draw class-balanced batches with a WeightedRandomSampler
    (train only) so both classes get equal gradient influence. See D3.1.

Eval quarantine (the honesty rule):
    This script NEVER loads the eval split. eval (unseen attacks A07–A19) is the
    sacred held-out set; measuring it lives in Phase 4's evaluate.py. Training
    that ever touched eval would make its EER a lie. See D3.1.

Augmentation (train-only, applied on-the-fly per sample, then the shared tail):
    resample 16k→8k → [augment_chunk: channel coloration + packet dropout + noise] →
    preprocess_chunk (μ-law → rms → pre-emphasis → fit → clamp, SHARED with
    serving, so no train/serve skew). See DECISION.md D1.1.

Serving is FP32 (Grad-CAM needs a backward pass) — there is NO INT8 export.
Resilient: the best-on-dev checkpoint is written to disk the moment it improves,
and a resume checkpoint (model+optimizer+scheduler+epoch) is written each epoch,
so an interrupted run (sleep/crash) picks up via --resume.

Reference: DECISION.md D3.1 (training design), D1.1 (canonical chain),
           D2.1 (LFCC-LCNN). FLOW.md §5 (model), §7 (AI-change ledger).
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import torchaudio

from backend.config import Config
from backend.features import TelephonyFeatureFusionEngine, spec_augment
from backend.losses import OCSoftmaxLoss
from backend.model import DetectSynthNet
from backend.audio import preprocess_chunk, preprocess_window, augment_chunk

# ─── Logging Setup ────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("detect-synth-train")


# ═══════════════════════════════════════════════════════════════════
# §1  TELEPHONY AUGMENTATION ENGINE
# ═══════════════════════════════════════════════════════════════════


class TelephonyAugmentor:
    """
    On-the-fly, TRAIN-ONLY stochastic augmentation prefix.

    Standard deepfake detectors fail on telephony audio because they train on
    pristine wideband recordings. Training on degraded audio forces the model
    to learn features that SURVIVE a phone channel.

    This class holds ONLY the stochastic regularizers. The deterministic
    telephony transform (μ-law → rms → pre-emphasis) is NOT here — it lives in
    `backend.audio.preprocess_chunk`, which the dataset applies AFTER this, so
    it is byte-identical to what the live and file serving paths do. Keeping
    the split clean is what prevents train/serve skew (see DECISION.md D1.1).

    Stages applied here (in order):
        1. Resample to 8kHz (if source is higher, e.g. ASVspoof at 16kHz)
        2. Random convolutive channel coloration (peaking-EQ biquads) [augment_chunk]
        3. Stochastic packet dropout (zeros out 10-50ms slices)   [augment_chunk]
        4. Additive white noise (10-40dB SNR)                     [augment_chunk]

    Coloration + the widened noise floor (D4.2) exist to stop the model
    memorizing the 6 training attacks' spectra; strength is Config-driven.

    Deliberately NOT here:
        - μ-law codec  → deterministic; lives in preprocess_chunk (shared).
        - gain jitter  → nullified by preprocess_chunk's rms normalization.

    Args:
        config:          Configuration object with audio parameters.
        source_rate:     Original sample rate of the dataset audio.
        enable_dropout:  Enable stochastic packet dropout.
        enable_noise:    Enable additive noise injection.
    """

    def __init__(
        self,
        config: Config,
        source_rate: int = 16000,
        enable_dropout: bool = True,
        enable_noise: bool = True,
    ) -> None:
        self.config = config
        self.source_rate = source_rate
        self.target_rate = config.SAMPLE_RATE  # 8000

        # Only the stochastic regularizers are toggled here. μ-law lives in
        # the deterministic preprocess_chunk (shared with serving); gain jitter
        # was removed (nullified by downstream rms). See DECISION.md D1.1.
        self.enable_dropout = enable_dropout
        self.enable_noise = enable_noise

        # Resampler: 16kHz → 8kHz (if needed)
        if self.source_rate != self.target_rate:
            self.resampler = torchaudio.transforms.Resample(
                orig_freq=self.source_rate,
                new_freq=self.target_rate,
            )
        else:
            self.resampler = None

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Resample to 8kHz and apply TRAIN-ONLY stochastic augmentation.

        This is the augmentation PREFIX only. The deterministic telephony
        transform (μ-law → rms → pre-emphasis) is applied afterwards by
        `preprocess_chunk` in the dataset, so it is IDENTICAL to what the
        live and file serving paths do. Keeping μ-law out of here avoids
        double-encoding, and gain jitter is dropped entirely because the
        downstream rms normalization erases absolute scale (it was dead).

        Args:
            waveform: Audio tensor [1, N] or [N], float32 in [-1, 1].

        Returns:
            Resampled + augmented waveform [N] (NOT yet preprocessed).
        """
        # Ensure 2D: [1, N]
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)

        # Step 1: Resample to 8kHz (deterministic, needed before chunking)
        if self.resampler is not None:
            waveform = self.resampler(waveform)

        waveform = waveform.squeeze(0)  # → [N]

        # Step 2: Stochastic augmentation (packet dropout + additive noise).
        # Shared implementation in backend/audio.py — the SAME regularizers,
        # defined once. μ-law / rms / pre-emphasis are NOT here (they belong
        # to the deterministic preprocess_chunk tail).
        if self.enable_dropout or self.enable_noise:
            waveform = augment_chunk(
                waveform,
                self.config,
                enable_dropout=self.enable_dropout,
                enable_noise=self.enable_noise,
            )

        return waveform  # [N]


# ═══════════════════════════════════════════════════════════════════
# §2  DATASET IMPLEMENTATIONS
# ═══════════════════════════════════════════════════════════════════


class ASVspoofDataset(Dataset):
    """
    PyTorch Dataset for the ASVspoof 2019 LA (Logical Access) corpus.

    Loads audio from FLAC files, applies telephony augmentation, and
    extracts random 500ms chunks for training.

    Expected directory structure:
        {data_dir}/
        ├── ASVspoof2019_LA_train/
        │   └── flac/
        │       ├── LA_T_1000137.flac
        │       └── ...
        ├── ASVspoof2019_LA_dev/
        │   └── flac/
        │       └── ...
        └── ASVspoof2019_LA_cm_protocols/
            ├── ASVspoof2019.LA.cm.train.trn.txt
            └── ASVspoof2019.LA.cm.dev.trl.txt

    Protocol file format (space-separated):
        SPEAKER_ID  UTTERANCE_ID  -  ATTACK_TYPE  KEY
        LA_0079     LA_T_1138215  -  -            bonafide
        LA_0079     LA_T_7706219  -  A01          spoof

    Args:
        data_dir:   Root directory of the ASVspoof 2019 LA dataset.
        split:      Dataset split: "train" or "dev". NEVER "eval" — the eval
                    split (unseen attacks A07–A19) is quarantined for Phase 4's
                    held-out measurement; training must never load it (D3.1).
        config:     Configuration object.
        augmentor:  TelephonyAugmentor instance (None to skip augmentation).
        limit:      If set, keep only the first `limit` samples (fast real-data
                    smoke test). None = use the whole split.
    """

    def __init__(
        self,
        data_dir: str | Path,
        split: str = "train",
        config: Config | None = None,
        augmentor: TelephonyAugmentor | None = None,
        limit: int | None = None,
    ) -> None:
        super().__init__()

        self.config = config or Config()
        self.augmentor = augmentor
        self.data_dir = Path(data_dir)

        # Resolve paths based on split. "eval" is intentionally unreachable:
        # it is the sacred held-out set (Phase 4), never a training input.
        if split == "train":
            self.audio_dir = self.data_dir / "ASVspoof2019_LA_train" / "flac"
            protocol_file = (
                self.data_dir
                / "ASVspoof2019_LA_cm_protocols"
                / "ASVspoof2019.LA.cm.train.trn.txt"
            )
        elif split == "dev":
            self.audio_dir = self.data_dir / "ASVspoof2019_LA_dev" / "flac"
            protocol_file = (
                self.data_dir
                / "ASVspoof2019_LA_cm_protocols"
                / "ASVspoof2019.LA.cm.dev.trl.txt"
            )
        elif split == "eval":
            raise ValueError(
                "Refusing to build a training/dev Dataset on the 'eval' split. "
                "eval (unseen attacks A07–A19) is quarantined as the held-out "
                "test set — measuring it lives in Phase 4's evaluate.py, never "
                "in the training loop. See DECISION.md D3.1."
            )
        else:
            raise ValueError(f"Invalid split '{split}'. Use 'train' or 'dev'.")

        # Validate paths exist
        if not self.audio_dir.exists():
            raise FileNotFoundError(
                f"Audio directory not found: {self.audio_dir}\n"
                f"Please download ASVspoof 2019 LA from the official source."
            )
        if not protocol_file.exists():
            raise FileNotFoundError(
                f"Protocol file not found: {protocol_file}\n"
                f"Please ensure the full ASVspoof 2019 LA dataset is extracted."
            )

        # Parse protocol file
        self.samples: list[tuple[str, int]] = []  # (utterance_id, label)
        with open(protocol_file, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    utterance_id = parts[1]
                    key = parts[4]  # "bonafide" or "spoof"
                    label = 0 if key == "bonafide" else 1
                    self.samples.append((utterance_id, label))

        if limit is not None and limit < len(self.samples):
            # Deterministic, class-preserving subset: interleave bonafide/spoof
            # so a small --limit smoke test still contains both classes (the
            # protocol lists all bonafide together, so a naive head() would be
            # all-spoof and EER would be undefined).
            bona = [s for s in self.samples if s[1] == 0]
            spoof = [s for s in self.samples if s[1] == 1]
            interleaved: list[tuple[str, int]] = []
            i = j = 0
            while len(interleaved) < limit and (i < len(bona) or j < len(spoof)):
                if j < len(spoof):
                    interleaved.append(spoof[j]); j += 1
                if len(interleaved) < limit and i < len(bona):
                    interleaved.append(bona[i]); i += 1
            self.samples = interleaved[:limit]

        n_bona = sum(1 for _, l in self.samples if l == 0)
        n_spoof = sum(1 for _, l in self.samples if l == 1)
        logger.info(
            f"ASVspoof {split}: {len(self.samples)} samples "
            f"({n_bona} bonafide, {n_spoof} spoof)"
        )

    def __len__(self) -> int:
        return len(self.samples)

    def class_balanced_weights(self) -> torch.Tensor:
        """
        Per-sample weights for a WeightedRandomSampler that draws the two
        classes with equal probability despite the ~9:1 spoof:bonafide split.

        weight(sample) = 1 / count(class of sample). Drawing len(dataset) times
        WITH replacement from these weights yields, in expectation, a 50/50
        class mix per epoch — so BCE gradients are no longer dominated by the
        spoof majority. Train-only (never applied to dev/eval). See D3.1.
        """
        counts: dict[int, int] = {0: 0, 1: 0}
        for _, label in self.samples:
            counts[label] += 1
        # Guard against an all-one-class subset (e.g. a tiny --limit).
        weights = [
            1.0 / counts[label] if counts[label] > 0 else 0.0
            for _, label in self.samples
        ]
        return torch.as_tensor(weights, dtype=torch.double)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        """
        Load audio → resample → (train-only augment) → random 500ms chunk →
        canonical preprocess. The final `preprocess_chunk` is the SAME
        deterministic transform the live and file serving paths apply, so the
        model trains and serves on one distribution (no train/serve skew).

        Returns:
            Tuple of (preprocessed chunk [4000], label [0 or 1]).
        """
        utterance_id, label = self.samples[idx]
        audio_path = self.audio_dir / f"{utterance_id}.flac"

        # Load audio file
        waveform, sample_rate = torchaudio.load(str(audio_path))
        # waveform shape: [channels, num_samples], typically [1, N]

        # Ensure mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # Resample + TRAIN-ONLY stochastic augmentation (dropout + noise).
        if self.augmentor is not None:
            waveform = self.augmentor(waveform)
        else:
            # No augmentor: resample only (deterministic), used for eval/dev.
            if sample_rate != self.config.SAMPLE_RATE:
                resampler = torchaudio.transforms.Resample(
                    sample_rate, self.config.SAMPLE_RATE
                )
                waveform = resampler(waveform)
            if waveform.dim() == 2:
                waveform = waveform.squeeze(0)

        # Ensure 1D: [N]
        if waveform.dim() == 2:
            waveform = waveform.squeeze(0)

        # Extract a random crop of the MODEL WINDOW (D6.1).
        # MODEL_WINDOW_SAMPLES == CHUNK_SAMPLES at the 500 ms default, so this
        # is unchanged unless MODEL_WINDOW_MS is raised. Training must crop the
        # same span the server will score, or we reintroduce train/serve skew at
        # the window level after eliminating it at the chunk level in Phase 1A.
        chunk_samples = getattr(
            self.config, "MODEL_WINDOW_SAMPLES", self.config.CHUNK_SAMPLES
        )
        n_samples = waveform.shape[0]

        if n_samples >= chunk_samples:
            # Random crop
            start = torch.randint(0, n_samples - chunk_samples + 1, (1,)).item()
            chunk = waveform[start : start + chunk_samples]
        else:
            # Shorter than the window: hand the raw signal to preprocess_window,
            # which REPEAT-pads it (D6.1). Zero-padding here would (a) disagree
            # with the serving path's padding and (b) make padding length a
            # label shortcut — measured 78.9% of bonafide vs 70.4% of spoof are
            # shorter than a 4 s window.
            chunk = waveform

        # ─── Canonical deterministic preprocessing (shared with serving) ──
        # preprocess_window applies preprocess_chunk to each CHUNK_SAMPLES slice
        # independently and concatenates — identical to what the live rolling
        # buffer does, and a no-op passthrough when the window is one chunk.
        chunk = preprocess_window(chunk, self.config)

        return chunk, label


class DryRunDataset(Dataset):
    """
    Synthetic dataset for instant pipeline verification.

    Generates random waveforms labeled as genuine (0) or synthetic (1)
    without requiring any external data. Used with --dry-run flag.

    The "genuine" waveforms are simple sine waves with harmonics
    (approximating voiced speech). The "synthetic" waveforms are pure
    noise (no harmonic structure). This gives the model a trivially
    learnable signal to verify the pipeline works end-to-end.

    Args:
        num_samples: Total number of synthetic samples to generate.
        config:      Configuration object.
    """

    def __init__(
        self,
        num_samples: int = 10,
        config: Config | None = None,
    ) -> None:
        super().__init__()
        self.config = config or Config()
        self.num_samples = num_samples

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        """
        Generate a synthetic waveform with a trivially distinguishable label.

        Even indices → "genuine" (harmonic sine wave), label 0
        Odd indices  → "synthetic" (random noise), label 1
        """
        chunk_samples = self.config.CHUNK_SAMPLES  # 4000
        t = torch.linspace(0, 0.5, chunk_samples)  # 500ms time axis

        if idx % 2 == 0:
            # "Genuine": harmonic sine wave (speech-like)
            freq = 200 + idx * 20  # Vary fundamental frequency
            waveform = 0.5 * torch.sin(2 * math.pi * freq * t)
            waveform += 0.2 * torch.sin(2 * math.pi * freq * 2 * t)  # Harmonic
            waveform += 0.05 * torch.randn(chunk_samples)  # Slight noise
            label = 0
        else:
            # "Synthetic": random noise (no harmonic structure)
            waveform = 0.3 * torch.randn(chunk_samples)
            waveform += 0.1 * torch.sin(2 * math.pi * 1500 * t)  # High tone
            label = 1

        # Normalize to [-1, 1]
        max_val = waveform.abs().max()
        if max_val > 0:
            waveform = waveform / max_val

        return waveform, label


# ═══════════════════════════════════════════════════════════════════
# §3  METRICS
# ═══════════════════════════════════════════════════════════════════


def compute_eer(
    labels: np.ndarray,
    scores: np.ndarray,
) -> tuple[float, float]:
    """
    Compute the Equal Error Rate (EER) — the point where the False
    Acceptance Rate equals the False Rejection Rate.

    EER is the standard metric for anti-spoofing evaluation, used in
    all ASVspoof challenges. Lower EER = better detection performance.

    Implementation uses efficient O(n log n) sorted threshold sweep
    without sklearn dependency.

    Args:
        labels: Ground truth binary labels. 0 = genuine, 1 = spoof.
        scores: Model prediction scores in [0.0, 1.0].

    Returns:
        Tuple of (eer_percentage, optimal_threshold).
    """
    labels = np.asarray(labels, dtype=np.int32)
    scores = np.asarray(scores, dtype=np.float64)

    n_genuine = np.sum(labels == 0)
    n_spoof = np.sum(labels == 1)

    if n_genuine == 0 or n_spoof == 0:
        logger.warning("EER computation requires both genuine and spoof samples.")
        return 50.0, 0.5  # Default to random chance

    # Sort by score ascending
    sorted_idx = np.argsort(scores)
    sorted_labels = labels[sorted_idx]
    sorted_scores = scores[sorted_idx]

    # Sweep threshold from lowest to highest score:
    # FRR = fraction of spoof samples BELOW threshold (missed detections)
    # FAR = fraction of genuine samples AT OR ABOVE threshold (false alarms)
    frr = np.cumsum(sorted_labels == 1) / n_spoof
    far = 1.0 - np.cumsum(sorted_labels == 0) / n_genuine

    # Find the threshold where FAR ≈ FRR (crossover point)
    abs_diff = np.abs(far - frr)
    min_idx = np.argmin(abs_diff)

    eer = (far[min_idx] + frr[min_idx]) / 2.0
    threshold = sorted_scores[min_idx]

    return eer * 100.0, threshold


# ═══════════════════════════════════════════════════════════════════
# §4  FEATURE EXTRACTION HELPER
# ═══════════════════════════════════════════════════════════════════


def extract_features_batch(
    feature_engine: TelephonyFeatureFusionEngine,
    waveforms: torch.Tensor,
) -> torch.Tensor:
    """
    Extract dual-domain features for a batch of waveforms.

    Iterates through the batch and applies TelephonyFeatureFusionEngine
    to each sample individually, then stacks the results.

    Args:
        feature_engine: Feature extraction module (on target device).
        waveforms:      Batch of waveforms [batch, 4000] on target device.

    Returns:
        Batch of fused features [batch, 2, 64, 32] on target device.
    """
    features = torch.stack([
        feature_engine(waveforms[i]) for i in range(waveforms.size(0))
    ])
    return features


# ═══════════════════════════════════════════════════════════════════
# §5  TRAINING LOOP
# ═══════════════════════════════════════════════════════════════════


def write_feature_sidecar(
    checkpoint_path: Path,
    config: Config,
    *,
    selection_eer_pct: float | None = None,
    seed: int | None = None,
    epochs: int | None = None,
    parameters: int | None = None,
) -> Path:
    """Write `<checkpoint>.meta.json` recording the feature contract (D5.4).

    WHY IT IS WRITTEN BESIDE EVERY BEST-CHECKPOINT SAVE, NOT ONLY AT THE END.
    A checkpoint is only meaningful alongside the feature configuration it was
    trained on, and mismatching them fails SILENTLY — measured on d42 after
    D5.1: class medians 0.9930 vs 0.9920, chunk EER 54.55% (worse than chance),
    server logging nothing and /health reporting healthy.

    Training saves the deployable weights the instant dev EER improves,
    precisely so a crash cannot lose the best model (D3.1). Writing the sidecar
    only after the final epoch broke that guarantee for anything that reads it:
    an interrupted run left a checkpoint with NO sidecar, and evaluate.py
    treats a missing sidecar as "unknown" and falls back to Config() defaults
    rather than refusing. For any run using a non-default feature contract —
    `--no-feature-norm`, `--wideband` — those defaults are the WRONG features,
    so the eval would silently produce a meaningless number.

    This machine has already rebooted mid-training once, so that is a real
    path, not a hypothetical one. The invariant is now: a checkpoint on disk
    always has its sidecar next to it.

    A sidecar rather than embedding in the .pth keeps the checkpoint format
    byte-compatible with every file written before this change, so "no sidecar"
    reads as UNKNOWN rather than MISMATCHED.
    """
    import json as _json

    meta_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".meta.json")
    payload = {
        "fingerprint": config.feature_fingerprint(),
        "feature_config": config.feature_config_summary(),
        "note": "Load this checkpoint only with a matching feature fingerprint. "
                "backend.main.load_model compares it at startup and degrades "
                "/health on mismatch.",
    }
    if selection_eer_pct is not None:
        payload["selection_eer_pct"] = round(float(selection_eer_pct), 4)
    if seed is not None:
        payload["seed"] = int(seed)
    if epochs is not None:
        payload["epochs"] = int(epochs)
    if parameters is not None:
        payload["parameters"] = int(parameters)

    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(_json.dumps(payload, indent=2))
    return meta_path


def _forward_for_loss(
    model: DetectSynthNet, features: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Forward once, return (loss input, synthetic score in [0, 1]).

    Under BCE the two are the same tensor and this is a no-op wrapper. Under
    the one-class objective (D7.3) they differ and MUST NOT be conflated: the
    loss is defined on the raw cos θ, while EER needs the [0, 1] synthetic
    score. Feeding the remapped score to OCSoftmaxLoss would halve the
    effective scale and move both margins without raising any error — the loss
    would still descend, and the model would just be optimising something other
    than what the config says. Centralised here so the training loop and the
    eval loop cannot drift apart on it.
    """
    if getattr(model, "_use_oc_softmax", False):
        cos = model.forward_cos(features)
        return cos, (1.0 - cos) * 0.5
    predictions = model(features)
    return predictions, predictions


def train_one_epoch(
    model: DetectSynthNet,
    feature_engine: TelephonyFeatureFusionEngine,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    epoch: int,
    gradient_clip: float = 1.0,
    config: Config | None = None,
) -> float:
    """
    Execute a single training epoch.

    Args:
        model:          DetectSynthNet model in training mode.
        feature_engine: Feature extractor (should be in eval mode for
                        deterministic transforms, but on the correct device).
        dataloader:     Training DataLoader.
        optimizer:      AdamW optimizer instance.
        loss_fn:        Binary Cross-Entropy loss function.
        device:         Compute device.
        epoch:          Current epoch number (for logging).
        gradient_clip:  Maximum gradient norm for clipping.
        config:         Supplies the SpecAugment knobs (D7.1). None = no
                        masking, which keeps every pre-D7.1 call site exact.

    Returns:
        Average training loss for this epoch.
    """
    model.train()
    total_loss = 0.0
    num_batches = 0

    for batch_idx, (waveforms, labels) in enumerate(dataloader):
        # Move data to device
        waveforms = waveforms.to(device)
        labels = labels.float().to(device).unsqueeze(1)  # [B] → [B, 1]

        # Feature extraction (no gradients needed for transforms)
        with torch.no_grad():
            features = extract_features_batch(feature_engine, waveforms)

            # SpecAugment masking — TRAIN-ONLY, after extraction AND after
            # D5.1 normalization, so the mask fill sits at the channel mean
            # (D7.1). generator=None uses the global RNG, which main() seeds
            # via torch.manual_seed: features are built here in the main
            # process, not in DataLoader workers, so that stays reproducible.
            if config is not None and config.AUG_SPEC_MASK_PROB > 0.0:
                features = spec_augment(features, config)

        # Forward pass — under BCE `loss_input` IS the prediction; under the
        # one-class objective it is the raw cos θ the loss is defined on (D7.3).
        loss_input, _ = _forward_for_loss(model, features)

        # Compute loss
        loss = loss_fn(loss_input, labels)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()

        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)

        # Parameter update
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

        # Log every 50 batches
        if (batch_idx + 1) % 50 == 0 or batch_idx == 0:
            logger.info(
                f"  Epoch {epoch:3d} │ Batch {batch_idx + 1:5d}/{len(dataloader)} │ "
                f"Loss: {loss.item():.6f}"
            )

    avg_loss = total_loss / max(num_batches, 1)
    return avg_loss


# ═══════════════════════════════════════════════════════════════════
# §6  EVALUATION LOOP
# ═══════════════════════════════════════════════════════════════════


@torch.no_grad()
def evaluate(
    model: DetectSynthNet,
    feature_engine: TelephonyFeatureFusionEngine,
    dataloader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
) -> tuple[float, float, float]:
    """
    Evaluate the model on a validation/test dataset.

    Collects all predictions and labels, computes average loss and EER.

    Args:
        model:          DetectSynthNet model (switched to eval mode internally).
        feature_engine: Feature extractor.
        dataloader:     Validation/test DataLoader.
        loss_fn:        Binary Cross-Entropy loss function.
        device:         Compute device.

    Returns:
        Tuple of (average_loss, eer_percentage, optimal_threshold).
    """
    model.eval()
    total_loss = 0.0
    num_batches = 0
    all_scores: list[float] = []
    all_labels: list[int] = []

    for waveforms, labels in dataloader:
        waveforms = waveforms.to(device)
        labels_tensor = labels.float().to(device).unsqueeze(1)

        # Feature extraction
        features = extract_features_batch(feature_engine, waveforms)

        # Forward pass — the loss and the EER score are the same tensor under
        # BCE and deliberately different under the one-class objective (D7.3).
        loss_input, predictions = _forward_for_loss(model, features)

        # Accumulate loss
        loss = loss_fn(loss_input, labels_tensor)
        total_loss += loss.item()
        num_batches += 1

        # Collect scores and labels for EER computation
        all_scores.extend(predictions.squeeze(1).cpu().numpy().tolist())
        all_labels.extend(labels.numpy().tolist())

    avg_loss = total_loss / max(num_batches, 1)

    # Compute EER
    eer, threshold = compute_eer(
        np.array(all_labels),
        np.array(all_scores),
    )

    return avg_loss, eer, threshold


# ═══════════════════════════════════════════════════════════════════
# §6b  HONEST PER-UTTERANCE EVALUATION  (see DECISION.md D3.4)
# ═══════════════════════════════════════════════════════════════════
#
# The dev metric above (evaluate) scores ONE random 500ms crop per utterance —
# the same random crop __getitem__ uses for training augmentation. That is fine
# as an augmentation but WRONG as a metric: a single random half-second is noisy
# and is not the ASVspoof per-utterance protocol. Measured impact (D3.4): random
# crop reported 26.7% dev EER where the true per-utterance number was 17.0% — a
# ~10-point artifact. So model selection, early-stopping, and the reported number
# must all use full-utterance scoring. Training still random-crops (augmentation);
# only evaluation changes.


def _utterance_windows(waveform: torch.Tensor, config: Config) -> torch.Tensor:
    """Non-overlapping 500ms windows covering the WHOLE utterance → [W, 4000].

    Utterances shorter than one window are zero-padded to a single window; a
    trailing partial (<500ms) tail is zero-padded into a final window so no audio
    is silently dropped. Identical windowing to the validated diagnose_eval.py.
    """
    n = getattr(config, "MODEL_WINDOW_SAMPLES", config.CHUNK_SAMPLES)
    total = waveform.shape[0]
    if total < n:
        # REPEAT-pad, not zero-pad (D6.1): padding length correlates with the
        # label (78.9% of bonafide vs 70.4% of spoof are shorter than a 4s
        # window), so silence-padding hands the model a shortcut. Must match
        # backend.audio.preprocess_window and the live rolling buffer.
        if total == 0:
            return torch.zeros(1, n)
        reps = -(-n // total)
        return waveform.repeat(reps)[:n].unsqueeze(0)
    chunks = []
    start = 0
    while start < total:
        seg = waveform[start:start + n]
        if seg.shape[0] < n:
            seg = F.pad(seg, (0, n - seg.shape[0]))
        chunks.append(seg)
        start += n
    return torch.stack(chunks)  # [W, 4000]


def balanced_dev_subset(
    dataset: "ASVspoofDataset", per_class: int, seed: int
) -> list[tuple[str, int]]:
    """A fixed, seed-deterministic balanced (per_class each) slice of dev.

    Used for per-epoch model selection: full-utterance scoring over ALL 24,844
    dev files every epoch is ~22 min/epoch (too slow), but a fixed balanced
    subset gives a low-variance, epoch-comparable selection signal in ~2–3 min.
    The SAME subset every epoch (fixed seed) makes the per-epoch numbers directly
    comparable. The final headline number is measured on the FULL dev set.
    """
    bona = [s for s in dataset.samples if s[1] == 0]
    spoof = [s for s in dataset.samples if s[1] == 1]
    rng = np.random.default_rng(seed)
    if per_class < len(spoof):
        idx = sorted(rng.choice(len(spoof), size=per_class, replace=False))
        spoof = [spoof[i] for i in idx]
    if per_class < len(bona):
        idx = sorted(rng.choice(len(bona), size=per_class, replace=False))
        bona = [bona[i] for i in idx]
    return bona + spoof


@torch.no_grad()
def score_utterances(
    model: DetectSynthNet,
    feature_engine: TelephonyFeatureFusionEngine,
    audio_dir: Path,
    samples: list[tuple[str, int]],
    device: torch.device,
    config: Config,
    progress_every: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """THE single full-utterance scoring implementation (see D3.4, D4.1).

    For each (utt_id, label): load FLAC → mono → resample to config.SAMPLE_RATE →
    split into ALL non-overlapping 500ms windows → canonical preprocess_chunk
    (byte-identical to the serving + training tail) → features → model → MEAN
    over windows = one score per utterance.

    This is the ONE place utterance scoring lives. The dev headline
    (evaluate_full_utterance) and the held-out eval measurement (evaluate.py)
    BOTH call it, so their EERs are produced by identical code and are directly
    comparable — no second implementation that could silently drift. MEAN
    aggregation beat MAX in the D3.4 diagnostic (16.95% vs 18.52%).

    Args:
        audio_dir:      Directory holding {utt_id}.flac files (dev OR eval — the
                        function is split-agnostic; the CALLER owns the honesty
                        rule about which split it may point here).
        samples:        list of (utterance_id, label) — label 0=bonafide, 1=spoof.
        progress_every: if >0, log a rate/ETA line every N utterances.

    Returns:
        (scores, labels) as float64 / int64 np.ndarrays aligned to `samples`
        order, so a caller can subset them (e.g. per-attack) by index.
    """
    model.eval()
    # One resampler per source rate (ASVspoof LA is 16k); cached to avoid rebuild.
    resamplers: dict[int, torchaudio.transforms.Resample] = {}
    scores = np.empty(len(samples), dtype=np.float64)
    labels = np.empty(len(samples), dtype=np.int64)
    t0 = time.time()

    for k, (utt_id, label) in enumerate(samples):
        waveform, sr = torchaudio.load(str(audio_dir / f"{utt_id}.flac"))
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sr != config.SAMPLE_RATE:
            if sr not in resamplers:
                resamplers[sr] = torchaudio.transforms.Resample(sr, config.SAMPLE_RATE)
            waveform = resamplers[sr](waveform)
        waveform = waveform.squeeze(0)

        windows = _utterance_windows(waveform, config)
        windows = torch.stack([preprocess_chunk(w, config) for w in windows]).to(device)
        features = extract_features_batch(feature_engine, windows)
        win_scores = model(features).squeeze(1).cpu().numpy()
        scores[k] = float(win_scores.mean())
        labels[k] = label

        if progress_every and (k + 1) % progress_every == 0:
            rate = (k + 1) / max(time.time() - t0, 1e-9)
            logger.info(
                f"  scored {k + 1}/{len(samples)} "
                f"({rate:.1f} utt/s, {(len(samples) - k - 1) / rate:.0f}s left)"
            )

    return scores, labels


@torch.no_grad()
def evaluate_full_utterance(
    model: DetectSynthNet,
    feature_engine: TelephonyFeatureFusionEngine,
    dataset: "ASVspoofDataset",
    device: torch.device,
    config: Config,
    loss_fn: nn.Module,
    subset: list[tuple[str, int]] | None = None,
) -> tuple[float, float, float]:
    """Honest per-utterance dev EER (see D3.4) — a thin wrapper over
    score_utterances (D4.1), so the dev headline and the held-out eval number
    are computed by the SAME code.

    subset=None scores the whole dataset (final headline); a subset list scores a
    fixed balanced slice for fast per-epoch selection.

    Returns (avg_loss, eer_pct, threshold) — same shape as evaluate().
    (loss_fn is accepted for call-site compatibility; the per-utterance BCE is
    computed directly on the aggregated probabilities for overfit logging.)
    """
    samples = subset if subset is not None else dataset.samples
    scores, labels = score_utterances(
        model, feature_engine, dataset.audio_dir, samples, device, config
    )
    eps = 1e-7
    s = np.clip(scores, eps, 1.0 - eps)
    losses = -(labels * np.log(s) + (1 - labels) * np.log(1.0 - s))
    eer, threshold = compute_eer(labels, scores)
    avg_loss = float(np.mean(losses)) if len(losses) else 0.0
    return avg_loss, eer, threshold


# ═══════════════════════════════════════════════════════════════════
# §7  CHECKPOINTING (resilient resume)
# ═══════════════════════════════════════════════════════════════════
#
# There is NO INT8 export. Serving runs FP32 end-to-end because
# conditional_gradcam() needs a backward pass, which quantized inference
# cannot provide (see DECISION.md D1.2/D2.1/D3.1). The prior INT8 block also
# targeted the deleted TCN/Conv1d layers, so it was doubly obsolete. Instead
# we make training RESILIENT: a full resume checkpoint is written every epoch
# (this machine is a CPU laptop that can sleep mid-run), and the best-on-dev
# weights are written the instant they improve.


def save_resume_checkpoint(
    path: str | Path,
    model: DetectSynthNet,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    epoch: int,
    best_eer: float,
) -> None:
    """
    Write a full training-state checkpoint so an interrupted run resumes
    exactly (model + optimizer moments + LR schedule + epoch + best-so-far).

    Distinct from the deployable weights file (`--output`), which holds ONLY
    `model.state_dict()` — that is what main.py loads to serve. This resume
    file is training bookkeeping, kept next to the weights as `*.resume.pth`.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "best_eer": best_eer,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
        },
        path,
    )


# ═══════════════════════════════════════════════════════════════════
# §8  MAIN ENTRY POINT
# ═══════════════════════════════════════════════════════════════════


def main() -> None:
    """
    CLI entry point for the Detect-Synth training pipeline.

    Usage:
        # Dry-run (instant pipeline verification, no dataset needed)
        python -m backend.train --dry-run

        # Full training on ASVspoof 2019 LA
        python -m backend.train --train --data-dir /path/to/LA

        # Resume training from a checkpoint
        python -m backend.train --train --data-dir /path/to/LA --resume weights/checkpoint.pth
    """
    parser = argparse.ArgumentParser(
        description="Detect-Synth Training Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m backend.train --dry-run
  python -m backend.train --train --data-dir ./data/ASVspoof2019_LA
  python -m backend.train --train --data-dir ./data/ASVspoof2019_LA --epochs 50
        """,
    )

    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Quick pipeline test with synthetic data (~5 seconds).",
    )
    mode_group.add_argument(
        "--train",
        action="store_true",
        help="Full training on ASVspoof 2019 LA dataset.",
    )

    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Root directory of the ASVspoof 2019 LA dataset (required for --train).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override max training epochs (default: from config).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override batch size (default: from config).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Override learning rate (default: from config).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="weights/detect_synth.pth",
        help="Output path for FP32 model (default: weights/detect_synth.pth).",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to a resume checkpoint (model+optimizer+scheduler+epoch) to continue from.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Use only the first N (class-interleaved) samples per split — a fast real-data smoke test.",
    )
    parser.add_argument(
        "--window-ms",
        type=int,
        default=None,
        help="Model input window in ms (D6.1). Default 500 = one streaming "
             "chunk (previous behaviour). 4000 = rolling context window; the "
             "server still emits a verdict every 500ms but scores the last N ms. "
             "Implies --adaptive-pool unless explicitly disabled.",
    )
    parser.add_argument(
        "--reverb-prob",
        type=float,
        default=None,
        help="Probability of applying room reverb per sample (D6.4). THE DEMO "
             "FIX: measured on ASVspoof PA, acoustic coupling raises false "
             "alarms on REAL humans from 1.7%% to 21.7%%. 0.5 = half the samples "
             "reverberated, so the model sees both clean and coupled audio. "
             "0 = off (default).",
    )
    parser.add_argument(
        "--spec-mask-prob",
        type=float,
        default=None,
        help="Probability of applying SpecAugment frequency+time masking per "
             "sample (D7.1). THE SHORTCUT-DENIAL LEVER: d62 scored worse than "
             "chance on four unseen neural-waveform attacks whose features are "
             "among the MOST separable in the eval set, i.e. it had memorised "
             "where the 6 training attacks sit instead of learning synthesis "
             "artifacts. Masking random bands makes that policy unreliable. "
             "0.5 = half the samples masked. 0 = off (default).",
    )
    parser.add_argument(
        "--spec-freq-mask-max",
        type=int,
        default=None,
        help="Max width of one frequency mask in bins (default 16 of 64 = 25%%, "
             "the same ratio SpecAugment uses). Width is drawn from [0, MAX].",
    )
    parser.add_argument(
        "--spec-time-mask-max",
        type=int,
        default=None,
        help="Max width of one time mask in frames (default 8 of 32 = 125 ms). "
             "Kept narrow on purpose: synthesis artifacts are near-stationary, "
             "so wide time masks destroy signal without denying a shortcut.",
    )
    parser.add_argument(
        "--oc-softmax",
        action="store_true",
        help="Train with the one-class angular objective instead of BCE (D7.3). "
             "BCE asks 'which of two classes?', which assumes the 6 training "
             "attacks represent the 13 unseen eval attacks — they do not, and "
             "d62 scored WORSE THAN CHANCE on four of them. One-class learning "
             "asks 'how far from bonafide?' instead: genuine speech is pulled "
             "into a tight cone, spoof pushed outside a wide one, and the gap "
             "between the margins makes rejection the default for anything "
             "unfamiliar. Removes a parameter rather than adding capacity.",
    )
    parser.add_argument(
        "--no-feature-norm",
        action="store_true",
        help="Disable D5.1 per-channel feature normalization, reproducing d42's "
             "feature contract (fingerprint 8be693ccab31). NOT a legacy switch: "
             "normalization halved DEV EER (16.72%% -> 9.30%%) but made UNSEEN-"
             "attack EER worse (24.90%% -> 26.80%%). Normalization lifts Log-Mel "
             "out of LFCC's ~14x shadow, and Log-Mel is where the memorisable "
             "per-attack fingerprints live — so it buys access to exactly the "
             "channel a shortcut prefers. Required to build on the d42 baseline.",
    )
    parser.add_argument(
        "--wideband",
        action="store_true",
        help="16 kHz wideband mode (D6.2). Sets SAMPLE_RATE=16000 and doubles "
             "the mel resolution to 128 bins so the 0-4 kHz band keeps the same "
             "detail while the 4-8 kHz band becomes visible. Measured: 51.2% of "
             "Fisher discriminant energy lives above 4 kHz and is discarded at "
             "8 kHz. ASVspoof FLAC is natively 16 kHz, so this also removes the "
             "resample step. Set as ONE flag because a half-applied wideband "
             "config (16 kHz with 64 mel bins) measured WORSE than 8 kHz.",
    )
    parser.add_argument(
        "--adaptive-pool",
        action="store_true",
        help="Length-agnostic AVG+MAX pooled head (D6.1). Required for windows "
             "longer than one chunk; otherwise the FC width scales with the "
             "time axis and couples the checkpoint to one exact window length.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible training (weights init, sampler, augmentation).",
    )
    parser.add_argument(
        "--dev-select-per-class",
        type=int,
        default=800,
        help="Per-epoch model selection uses a fixed balanced dev subset of this "
             "many utterances PER CLASS, scored full-utterance (see D3.4). The final "
             "headline EER is measured on the FULL dev set. 0 = use full dev every "
             "epoch (slow).",
    )

    args = parser.parse_args()

    # ─── Reproducibility ──────────────────────────────────────────
    # A reported EER must be reproducible to be honest (proof-as-you-go): seed
    # every RNG that touches init, the class-balanced sampler draw order, and
    # the stochastic augmentation. Not bit-exact across machines/torch builds,
    # but a fixed seed makes a single machine's run repeatable.
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # ─── Configuration ────────────────────────────────────────────
    config = Config()
    # D6.1 — context window / length-agnostic head are OPT-IN so the shipped
    # defaults keep serving existing checkpoints (d42/d51) unchanged.
    _overrides = {}
    if getattr(args, "wideband", False):
        _overrides.update(
            SAMPLE_RATE=16000,
            N_MELS=128,
            FEATURE_FREQ_BINS=128,
        )
    if getattr(args, "window_ms", None):
        _overrides["MODEL_WINDOW_MS"] = int(args.window_ms)
        # A multi-chunk window without adaptive pooling would build a head tied
        # to that exact length; enable it unless the user is deliberately at 500.
        if int(args.window_ms) != config.CHUNK_DURATION_MS:
            _overrides["LCNN_USE_ADAPTIVE_POOL"] = True
    if getattr(args, "adaptive_pool", False):
        _overrides["LCNN_USE_ADAPTIVE_POOL"] = True
    if getattr(args, "reverb_prob", None) is not None:
        _overrides["AUG_REVERB_PROB"] = float(args.reverb_prob)
    if getattr(args, "no_feature_norm", False):
        _overrides["APPLY_FEATURE_NORM"] = False
    if getattr(args, "oc_softmax", False):
        _overrides["LCNN_USE_OC_SOFTMAX"] = True
    if getattr(args, "spec_mask_prob", None) is not None:
        _overrides["AUG_SPEC_MASK_PROB"] = float(args.spec_mask_prob)
    if getattr(args, "spec_freq_mask_max", None) is not None:
        _overrides["AUG_SPEC_FREQ_MASK_MAX"] = int(args.spec_freq_mask_max)
    if getattr(args, "spec_time_mask_max", None) is not None:
        _overrides["AUG_SPEC_TIME_MASK_MAX"] = int(args.spec_time_mask_max)
    if _overrides:
        from dataclasses import replace as _replace
        config = _replace(config, **_overrides)
        logger.info(f"D6.1 overrides: {_overrides}")
        logger.info(f"  MODEL_WINDOW_SAMPLES={config.MODEL_WINDOW_SAMPLES}  "
                    f"FEATURE_TIME_FRAMES={config.FEATURE_TIME_FRAMES}  "
                    f"fingerprint={config.feature_fingerprint()}")
    device = config.DEVICE
    max_epochs = args.epochs or config.MAX_EPOCHS
    batch_size = args.batch_size or config.BATCH_SIZE
    learning_rate = args.lr or config.LEARNING_RATE

    logger.info("=" * 65)
    logger.info("  DETECT-SYNTH TRAINING PIPELINE")
    logger.info("=" * 65)
    logger.info(f"  Mode:           {'DRY-RUN' if args.dry_run else 'FULL TRAINING'}")
    logger.info(f"  Device:         {device}")
    logger.info(f"  Epochs:         {max_epochs}")
    logger.info(f"  Batch Size:     {batch_size}")
    logger.info(f"  Learning Rate:  {learning_rate}")
    logger.info(f"  Output:         {args.output}")
    logger.info("=" * 65)

    # ─── Initialize Model & Feature Engine ────────────────────────
    model = DetectSynthNet(config).to(device)
    feature_engine = TelephonyFeatureFusionEngine(config).to(device).eval()

    # Log parameter counts
    param_breakdown = model.count_parameters_by_component()
    logger.info("Model parameter breakdown:")
    for component, count in param_breakdown.items():
        logger.info(f"  {component}: {count:,}")

    # Resume is applied AFTER the optimizer and scheduler are constructed
    # (a full checkpoint restores their state too). We only remember the path
    # here; the actual restore happens further down. start_epoch defaults to 1.
    start_epoch = 1

    # ─── Setup Datasets ───────────────────────────────────────────
    if args.dry_run:
        # Dry-run: synthetic data, 2 epochs, tiny batch
        max_epochs = 2
        batch_size = 5

        # A dry-run trains on RANDOM NOISE for 2 epochs. Letting it inherit the
        # default --output silently overwrites the checkpoint the server loads
        # with a garbage model, and /health still reports healthy because the
        # feature fingerprint matches. This actually happened while verifying
        # D7.1's wiring. A pipeline smoke-test must never be able to touch the
        # deployable weights; redirect unless the caller named a path.
        if args.output == parser.get_default("output"):
            args.output = "weights/detect_synth.dryrun.pth"
            logger.info(f"Dry-run: output redirected to {args.output} "
                        f"(the serving checkpoint is never overwritten by a smoke-test)")

        train_dataset = DryRunDataset(num_samples=10, config=config)
        val_dataset = DryRunDataset(num_samples=6, config=config)

        logger.info(f"Dry-run: {len(train_dataset)} train + {len(val_dataset)} val samples")

    else:
        # Full training: ASVspoof 2019 LA
        if args.data_dir is None:
            logger.error(
                "ERROR: --data-dir is required for --train mode.\n"
                "Usage: python -m backend.train --train --data-dir /path/to/LA"
            )
            sys.exit(1)

        augmentor = TelephonyAugmentor(config, source_rate=16000)

        train_dataset = ASVspoofDataset(
            data_dir=args.data_dir,
            split="train",
            config=config,
            augmentor=augmentor,
            limit=args.limit,
        )
        val_dataset = ASVspoofDataset(
            data_dir=args.data_dir,
            split="dev",
            config=config,
            augmentor=None,  # No augmentation for validation
            limit=args.limit,
        )

    # ─── Class-balanced sampling (train only, real data only) ─────────
    # ASVspoof LA is ~90% spoof. A WeightedRandomSampler draws both classes
    # with equal probability so BCE gradients aren't swamped by the majority
    # (see D3.1). Dry-run data is already 50/50, so it uses plain shuffling.
    # A sampler and shuffle=True are mutually exclusive in DataLoader.
    train_sampler = None
    if not args.dry_run:
        weights = train_dataset.class_balanced_weights()
        train_sampler = torch.utils.data.WeightedRandomSampler(
            weights=weights,
            num_samples=len(train_dataset),
            replacement=True,
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        num_workers=0,  # Avoid multiprocessing issues with torchaudio
        drop_last=False,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
        pin_memory=(device.type == "cuda"),
    )

    # ─── Optimizer, Loss, Scheduler ───────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=config.WEIGHT_DECAY,
    )

    # BCELoss (not BCEWithLogitsLoss) because model outputs sigmoid probs.
    # Under --oc-softmax the objective changes to one-class angular margins
    # (D7.3); the model's output head changed to match when it was built.
    if config.LCNN_USE_OC_SOFTMAX:
        loss_fn = OCSoftmaxLoss(
            margin_bonafide=config.OC_MARGIN_BONAFIDE,
            margin_spoof=config.OC_MARGIN_SPOOF,
            alpha=config.OC_ALPHA,
        )
        logger.info(f"Objective: OC-Softmax ({loss_fn.extra_repr()})")
    else:
        loss_fn = nn.BCELoss()

    # Cosine annealing with linear warmup
    def lr_lambda(epoch: int) -> float:
        if epoch < config.WARMUP_EPOCHS:
            # Linear warmup
            return max(0.1, epoch / max(config.WARMUP_EPOCHS, 1))
        else:
            # Cosine annealing
            progress = (epoch - config.WARMUP_EPOCHS) / max(
                max_epochs - config.WARMUP_EPOCHS, 1
            )
            return max(0.01, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # ─── Training Loop ────────────────────────────────────────────
    best_eer = float("inf")
    patience_counter = 0
    best_model_state = None

    # ─── Restore full resume checkpoint (if any) ──────────────────
    # A resume file carries model + optimizer + scheduler + epoch + best_eer,
    # so an interrupted run continues at the exact optimizer moment and LR
    # phase — not a cold restart with a warm model. Missing file → fresh start.
    if args.resume:
        ckpt_path = Path(args.resume)
        if ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state"])
            optimizer.load_state_dict(ckpt["optimizer_state"])
            scheduler.load_state_dict(ckpt["scheduler_state"])
            start_epoch = int(ckpt.get("epoch", 0)) + 1
            best_eer = float(ckpt.get("best_eer", float("inf")))
            logger.info(
                f"Resumed from {ckpt_path} → starting at epoch {start_epoch} "
                f"(best EER so far: {best_eer:.2f}%)"
            )
        else:
            logger.warning(f"Resume checkpoint not found: {ckpt_path}. Starting fresh.")

    # Deployable weights path (model_state only — what main.py loads to serve)
    # and the training-bookkeeping resume path that sits next to it.
    fp32_path = Path(args.output)
    resume_path = fp32_path.with_suffix(".resume.pth")

    # ─── Honest per-utterance dev selection subset (D3.4) ─────────────
    # Real training selects the best epoch on a FIXED balanced dev subset scored
    # full-utterance (not a single random crop). Dry-run keeps the fast synthetic
    # crop metric (its DryRunDataset has no audio files to window).
    use_full_utterance_eval = not args.dry_run
    dev_select_subset = None
    if use_full_utterance_eval and args.dev_select_per_class > 0:
        dev_select_subset = balanced_dev_subset(
            val_dataset, per_class=args.dev_select_per_class, seed=args.seed
        )
        logger.info(
            f"Per-epoch selection: {len(dev_select_subset)} dev utterances "
            f"(balanced, full-utterance MEAN scoring). Headline EER = full dev at end."
        )

    logger.info("")
    logger.info("Starting training...")
    logger.info("-" * 65)

    for epoch in range(start_epoch, max_epochs + 1):
        epoch_start = time.perf_counter()

        # Train
        train_loss = train_one_epoch(
            model=model,
            feature_engine=feature_engine,
            dataloader=train_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            epoch=epoch,
            gradient_clip=config.GRADIENT_CLIP_MAX_NORM,
            config=config,
        )

        # Evaluate — honest per-utterance dev EER for real training (D3.4);
        # fast synthetic crop metric for dry-run.
        if use_full_utterance_eval:
            val_loss, val_eer, val_threshold = evaluate_full_utterance(
                model=model,
                feature_engine=feature_engine,
                dataset=val_dataset,
                device=device,
                config=config,
                loss_fn=loss_fn,
                subset=dev_select_subset,
            )
        else:
            val_loss, val_eer, val_threshold = evaluate(
                model=model,
                feature_engine=feature_engine,
                dataloader=val_loader,
                loss_fn=loss_fn,
                device=device,
            )

        # Step learning rate scheduler
        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]

        epoch_time = time.perf_counter() - epoch_start

        # Log epoch summary
        logger.info(
            f"Epoch {epoch:3d}/{max_epochs} │ "
            f"Train Loss: {train_loss:.6f} │ "
            f"Val Loss: {val_loss:.6f} │ "
            f"EER: {val_eer:.2f}% │ "
            f"LR: {current_lr:.2e} │ "
            f"Time: {epoch_time:.1f}s"
        )

        # Early stopping check + IMMEDIATE best-weights persistence.
        # We write the deployable weights the instant dev EER improves, so even
        # a hard crash later never loses the best model (resilience, D3.1).
        if val_eer < best_eer:
            best_eer = val_eer
            patience_counter = 0
            # Deep clone, NOT state_dict().copy(): .copy() shallow-copies the
            # OrderedDict but its tensors stay references to the LIVE params,
            # which optimizer.step() keeps mutating — so a "best" snapshot taken
            # that way silently becomes the latest (worse) weights. Clone to
            # detached CPU tensors to freeze a real point-in-time snapshot.
            best_model_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            fp32_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(best_model_state, fp32_path)
            # Sidecar goes with EVERY best save, not just the final one — an
            # interrupted run must never leave a checkpoint whose feature
            # contract is unknown, because evaluate.py falls back to Config()
            # defaults in that case instead of refusing (D5.4).
            write_feature_sidecar(
                fp32_path, config,
                selection_eer_pct=best_eer, seed=args.seed,
                epochs=max_epochs, parameters=model.count_parameters(),
            )
            logger.info(
                f"  ★ New best EER: {best_eer:.2f}% (threshold: {val_threshold:.4f}) "
                f"→ saved {fp32_path}"
            )
        else:
            patience_counter += 1

        # Write a full resume checkpoint EVERY epoch (this CPU laptop can sleep
        # mid-run). Cheap for a 242K-param model; buys crash/sleep recovery.
        save_resume_checkpoint(
            resume_path, model, optimizer, scheduler, epoch, best_eer
        )

        if patience_counter >= config.EARLY_STOPPING_PATIENCE:
            logger.info(
                f"Early stopping triggered after {patience_counter} epochs "
                f"without improvement. Best EER: {best_eer:.2f}%"
            )
            break

    # ─── Restore Best Model ───────────────────────────────────────
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        logger.info(f"Restored best model (selection EER: {best_eer:.2f}%)")

    # ─── Save FP32 Weights (final write — best already persisted above) ─
    fp32_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), fp32_path)
    logger.info(f"FP32 model saved: {fp32_path}")

    # ─── Feature-config sidecar (DECISION.md D5.4) ──────────────────────
    # Rewritten here at the end so the final metadata (definitive selection EER)
    # supersedes whatever the last best-epoch save recorded. The sidecar itself
    # already exists by now — write_feature_sidecar runs on every best save, so
    # an interrupted run still leaves a checkpoint with a valid feature
    # contract beside it. See that function's docstring.
    meta_path = write_feature_sidecar(
        fp32_path, config,
        selection_eer_pct=best_eer, seed=args.seed,
        epochs=max_epochs, parameters=model.count_parameters(),
    )
    logger.info(f"Feature-config sidecar: {meta_path} "
                f"(fingerprint {config.feature_fingerprint()})")

    # No INT8 export: serving is FP32 end-to-end (Grad-CAM needs autograd).
    # See DECISION.md D1.2/D2.1/D3.1.

    # ─── Honest headline EER on the FULL dev set (D3.4) ───────────────
    # Per-epoch selection used a balanced subset for speed; the reported number
    # is the best model scored full-utterance over ALL dev utterances (the real
    # ~9:1 prior; EER is prior-independent so this is comparable, and it is the
    # complete picture). The quarantined eval split (unseen attacks) is Phase 4.
    headline_eer = best_eer
    if use_full_utterance_eval:
        logger.info("")
        logger.info("Scoring FULL dev set (full-utterance) for the honest headline…")
        _, headline_eer, headline_thr = evaluate_full_utterance(
            model=model,
            feature_engine=feature_engine,
            dataset=val_dataset,
            device=device,
            config=config,
            loss_fn=loss_fn,
            subset=None,
        )
        logger.info(
            f"  FULL dev EER (per-utterance, all {len(val_dataset)} files): "
            f"{headline_eer:.2f}% (threshold: {headline_thr:.4f})"
        )

    # ─── Final Summary ────────────────────────────────────────────
    logger.info("")
    logger.info("=" * 65)
    logger.info("  TRAINING COMPLETE")
    logger.info("=" * 65)
    logger.info(f"  Selection EER:  {best_eer:.2f}%  (balanced dev subset)")
    logger.info(f"  Headline EER:   {headline_eer:.2f}%  (full dev, per-utterance)")
    logger.info(f"  FP32 model:     {fp32_path}")
    logger.info(f"  Resume ckpt:    {resume_path}")
    logger.info(f"  Device used:    {device}")
    logger.info(f"  Parameters:     {model.count_parameters():,}")
    logger.info("=" * 65)

    if args.dry_run:
        logger.info("")
        logger.info("✅ DRY-RUN PASSED — Pipeline verified end-to-end!")
        logger.info("   Next: Download ASVspoof 2019 LA and run:")
        logger.info("   python -m backend.train --train --data-dir /path/to/LA")


if __name__ == "__main__":
    main()
