"""
Detect-Synth — Score-level model fusion (DECISION.md D7.5)

WHY THIS EXISTS.
    Four single-model training runs plateaued, three of them regressions. The
    per-attack tables showed why: d42 (8 kHz) and d62 (16 kHz) fail on DISJOINT
    attack sets, and pooled EER averaged that structure away.

        attack   d42     d62
        A07     43.69    2.49    <- d62 solves d42's WORST attack
        A16     28.24    1.52
        A19     15.69    0.30
        A10     39.21   76.40    <- d62 inverts
        A11     19.43   68.03

    Measured: d42 alone 24.90% -> fused 20.26% on unseen attacks A07-A19, with
    equal weights and NO fitting. Leave-attacks-out CV puts the conservative
    estimate at 21.68%.

THREE DESIGN CONSTRAINTS, EACH LEARNED THE HARD WAY.

 1. NORMALISATION CONSTANTS ARE FROZEN, NOT COMPUTED PER BATCH.
    Two models emit scores on different scales, so they must be normalised
    before averaging. Per-split z-normalisation scores slightly better but
    needs a BATCH to compute mean/std over. At serving time exactly one live
    call arrives. A fusion that only works on a benchmark file is not a
    product, so the constants are frozen from dev and applied verbatim
    everywhere.

 2. WEIGHTS ARE UNTUNED (EQUAL), DELIBERATELY.
    Fitting the weight on dev was tried first — the textbook-correct way to
    avoid tuning on test. It chose "use d62 alone, discard d42" and LOST 5.03
    points on eval, because dev ranks the two models backwards (d62 1.92% vs
    d42 15.85% on dev; the reverse on eval). Equal weights need no tuning set
    at all, and the weight curve is flat from 0.4 to 0.7 (21.47% -> 20.22%),
    so the exact value is not load-bearing.

 3. EACH MEMBER GETS AUDIO AT ITS OWN NATIVE SAMPLE RATE.
    d42 is an 8 kHz model, d62 a 16 kHz one. Feeding d62 upsampled 8 kHz audio
    (no content above 4 kHz) measurably costs 2.8 EER points — degraded, not
    fatal, but a silent tax. So the WIRE carries the highest rate any member
    needs and this module resamples down per member, which is exactly what
    evaluate.py does. Serving therefore matches evaluation instead of
    approximating it.
"""
from __future__ import annotations

import json
import logging
from dataclasses import replace
from pathlib import Path

import torch
import torchaudio

from backend.audio import preprocess_chunk
from backend.config import Config
from backend.features import TelephonyFeatureFusionEngine
from backend.model import DetectSynthNet

logger = logging.getLogger(__name__)


class FusionMember:
    """One model in the ensemble, with the exact feature contract it was trained on.

    The Config is rebuilt FROM THE CHECKPOINT'S SIDECAR rather than from
    defaults (D6.3/D5.4). Assuming defaults is how a checkpoint silently gets
    scored with the wrong features — measured on d42 under D5.1 normalization:
    every input scored ~0.99 and chunk EER hit 54.55%, worse than chance, with
    nothing logged.
    """

    def __init__(self, checkpoint: str | Path, device: torch.device) -> None:
        self.checkpoint = Path(checkpoint)
        meta_path = self.checkpoint.with_suffix(self.checkpoint.suffix + ".meta.json")
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Fusion member {self.checkpoint.name} has no feature sidecar "
                f"({meta_path.name}). Refusing to load: without it the feature "
                f"contract is unknown, and guessing it fails silently (D5.4)."
            )
        fc = json.loads(meta_path.read_text())["feature_config"]
        self.config = replace(
            Config(),
            SAMPLE_RATE=fc["sample_rate"],
            N_MELS=fc["n_mels"],
            FEATURE_FREQ_BINS=fc["n_mels"],
            APPLY_FEATURE_NORM=fc["apply_feature_norm"],
        )
        # The sidecar is authoritative; verify our reconstruction reproduces it.
        if self.config.feature_fingerprint() != fc["fingerprint"]:
            raise ValueError(
                f"Rebuilt config for {self.checkpoint.name} fingerprints as "
                f"{self.config.feature_fingerprint()} but its sidecar says "
                f"{fc['fingerprint']}. The two disagree about how features are "
                f"built; loading anyway would score with the wrong features."
            )

        self.features = TelephonyFeatureFusionEngine(self.config).to(device).eval()
        self.model = DetectSynthNet(self.config).to(device).eval()
        state = torch.load(self.checkpoint, map_location=device, weights_only=True)
        state = state.get("model_state_dict", state)
        # strict=True on purpose: a partially-loaded model would emit confident
        # garbage from randomly-initialised layers.
        self.model.load_state_dict(state, strict=True)
        self._resamplers: dict[int, torchaudio.transforms.Resample] = {}
        self.device = device

    @property
    def sample_rate(self) -> int:
        return self.config.SAMPLE_RATE

    def to_native_rate(self, wave: torch.Tensor, wire_rate: int) -> torch.Tensor:
        """Resample wire audio to this member's training rate.

        Downsampling discards a band the member never saw and is safe.
        UPSAMPLING CANNOT INVENT ONE — a 16 kHz member fed upsampled 8 kHz audio
        sees an empty 4-8 kHz band. That is legal but lossy, so it is logged
        once rather than passing unnoticed.
        """
        if wire_rate == self.sample_rate:
            return wave
        if wire_rate < self.sample_rate and not getattr(self, "_warned_up", False):
            logger.warning(
                f"{self.checkpoint.name} trained at {self.sample_rate} Hz but the "
                f"wire carries {wire_rate} Hz. Upsampling cannot restore the "
                f"missing band; this member runs degraded (measured: +2.8 EER "
                f"points for d62). Raise the wire rate to fix."
            )
            self._warned_up = True
        if wire_rate not in self._resamplers:
            self._resamplers[wire_rate] = torchaudio.transforms.Resample(
                wire_rate, self.sample_rate
            ).to(self.device)
        return self._resamplers[wire_rate](wave)

    @torch.no_grad()
    def score(self, wave: torch.Tensor, wire_rate: int) -> float:
        """Wire audio → this member's raw score in [0, 1]."""
        native = self.to_native_rate(wave, wire_rate)
        chunk = preprocess_chunk(native, self.config)
        feats = self.features(chunk).unsqueeze(0)
        return float(self.model(feats).item())


class FusionEngine:
    """Weighted z-score fusion over N members. Emits one [0, 1] synthetic score.

    The output keeps the serving contract (higher = more synthetic, bounded in
    [0, 1]) so smoothing, thresholds, verdicts and the frontend are unchanged.
    The z-sum is squashed with a logistic, which is strictly monotone and
    therefore leaves EER mathematically identical — it is a presentation
    change, not a calibration. Thresholds are set empirically by
    calibrate_thresholds.py, which is how they were always derived.
    """

    def __init__(
        self,
        checkpoints: tuple[str, ...],
        weights: tuple[float, ...],
        norm_mean: tuple[float, ...],
        norm_std: tuple[float, ...],
        device: torch.device,
    ) -> None:
        n = len(checkpoints)
        if not (len(weights) == len(norm_mean) == len(norm_std) == n):
            raise ValueError(
                f"fusion config length mismatch: {n} checkpoints, "
                f"{len(weights)} weights, {len(norm_mean)} means, "
                f"{len(norm_std)} stds — all four must align by index."
            )
        if n < 2:
            raise ValueError("fusion needs at least 2 members")
        if any(s <= 0 for s in norm_std):
            raise ValueError(f"non-positive normalisation std in {norm_std}")
        total = sum(weights)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"fusion weights must sum to 1.0, got {total}")

        self.members = [FusionMember(c, device) for c in checkpoints]
        self.weights = weights
        self.norm_mean = norm_mean
        self.norm_std = norm_std
        self.device = device
        # The wire must carry at least the highest rate any member needs;
        # anything lower silently degrades that member (see to_native_rate).
        self.required_wire_rate = max(m.sample_rate for m in self.members)
        logger.info(
            "Fusion ready: "
            + ", ".join(
                f"{m.checkpoint.name}@{m.sample_rate}Hz(w={w:.2f})"
                for m, w in zip(self.members, self.weights)
            )
            + f" | required wire rate {self.required_wire_rate} Hz"
        )

    @torch.no_grad()
    def score(self, wave: torch.Tensor, wire_rate: int) -> tuple[float, list[float]]:
        """Wire audio → (fused score in [0,1], per-member raw scores).

        Per-member scores are returned so /health and the debug path can show
        WHICH member drove a verdict — with two models that disagree by design,
        a single fused number alone would be undiagnosable.
        """
        raw = [m.score(wave, wire_rate) for m in self.members]
        z = sum(
            w * (r - mu) / sd
            for w, r, mu, sd in zip(self.weights, raw, self.norm_mean, self.norm_std)
        )
        fused = float(torch.sigmoid(torch.tensor(z)).item())
        return fused, raw
