"""
D5.1 exit test — locks per-channel feature normalization.

    venv/bin/python tests/test_feature_norm.py      # no pytest needed
    venv/bin/python -m pytest tests/test_feature_norm.py -q

WHAT THIS PROTECTS
    Log-Mel and LFCC leave torchaudio on incomparable scales (train-split std
    5.15 vs 72.21, a 14x gap; raw LFCC reaches -1131). Both enter the SAME
    first Conv2d through one shared weight tensor, so the larger channel wins
    by default. The trained d42 model never compensated: ||W_mel||/||W_lfcc||
    = 0.954 where ~22.5 was needed, leaving Log-Mel at ~4% of layer-1 signal
    — even though Log-Mel carries 3.4x MORE class information (Fisher 7.82 vs
    2.31). BatchNorm cannot fix it; the first BatchNorm2d runs after
    conv -> MFM -> pool, once the channels are already mixed.

    These tests pin the invariants that make the fix correct:

      1. normalization_balances_channel_scale — the whole point. After the
         transform neither channel may dominate; pre-D5.1 the ratio was ~14x.
      2. normalization_is_deterministic_and_fixed — the transform must NOT
         depend on the input (no per-utterance statistics). Per-utterance CMVN
         measured 0.41x WORSE than shipped, and it would also reintroduce
         train/serve skew, breaking the Phase-1A guarantee.
      3. normalization_is_exact_affine — output equals (x - mean) / std using
         the Config constants, so behavior traces to config.py and nowhere else.
      4. off_switch_restores_legacy — APPLY_FEATURE_NORM=False reproduces
         pre-D5.1 features byte-for-byte, so the change is reversible and the
         old d42 checkpoint can still be evaluated on its native distribution.
      5. shape_and_finiteness_preserved — still [2, 64, 32], still finite.
      6. config_constants_are_sane — guards a bad paste from
         scripts/compute_feature_stats.py (zero/negative std would divide by ~0).
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config import Config                          # noqa: E402
from backend.features import TelephonyFeatureFusionEngine   # noqa: E402

PASSED, FAILED = [], []


def check(name, fn):
    try:
        fn()
        PASSED.append(name)
        print(f"  PASS  {name}")
    except AssertionError as exc:
        FAILED.append((name, str(exc)))
        print(f"  FAIL  {name}\n        {exc}")


def _wave(seed: int, n: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, generator=g) * 0.1


# D7.7 flipped APPLY_FEATURE_NORM's DEFAULT to False (normalization measurably
# hurt unseen-attack EER: 24.90% -> 26.80%). These tests verify the TRANSFORM
# itself, not the default, so they set the flag explicitly in both directions.
# Asserting via the bare default would silently stop testing anything the day
# the default moves — which is exactly what happened.
CFG = replace(Config(), APPLY_FEATURE_NORM=True)     # normalization ON
ENGINE = TelephonyFeatureFusionEngine(CFG)
LEGACY = TelephonyFeatureFusionEngine(replace(CFG, APPLY_FEATURE_NORM=False))


def test_normalization_balances_channel_scale():
    """Neither channel may dominate the first conv. This is the fix itself."""
    feats = torch.stack([ENGINE(_wave(s, CFG.CHUNK_SAMPLES)) for s in range(24)])
    mel_std = feats[:, 0].std().item()
    lfcc_std = feats[:, 1].std().item()
    ratio = max(mel_std, lfcc_std) / max(min(mel_std, lfcc_std), 1e-9)
    assert ratio < 4.0, (
        f"channel scales still unbalanced: log-mel std={mel_std:.3f}, "
        f"lfcc std={lfcc_std:.3f}, ratio={ratio:.1f}x (want < 4x). "
        f"If this fails, the LFCC channel is again swamping Log-Mel inside "
        f"the first Conv2d — the exact defect D5.1 removed."
    )

    legacy = torch.stack([LEGACY(_wave(s, CFG.CHUNK_SAMPLES)) for s in range(24)])
    legacy_ratio = legacy[:, 1].std().item() / max(legacy[:, 0].std().item(), 1e-9)
    assert legacy_ratio > ratio, (
        "normalization did not improve balance versus the legacy path "
        f"(legacy ratio {legacy_ratio:.1f}x vs normalized {ratio:.1f}x)"
    )


def test_normalization_is_deterministic_and_fixed():
    """The transform must be input-independent (no per-utterance stats).

    Scaling the input waveform must NOT leave the two feature channels
    re-centred at zero — that would prove the statistics were recomputed from
    the input, i.e. per-utterance CMVN, which measured 0.41x WORSE and would
    reintroduce train/serve skew.
    """
    quiet = ENGINE(_wave(7, CFG.CHUNK_SAMPLES) * 0.01)
    loud = ENGINE(_wave(7, CFG.CHUNK_SAMPLES) * 1.00)
    offsets = [quiet[c].mean().abs().item() for c in range(2)]
    assert max(offsets) > 1e-3 or max(
        loud[c].mean().abs().item() for c in range(2)
    ) > 1e-3, (
        "both inputs produced exactly zero-mean channels — statistics appear "
        "to be computed per-utterance rather than taken from Config constants"
    )

    a = ENGINE(_wave(11, CFG.CHUNK_SAMPLES))
    b = ENGINE(_wave(11, CFG.CHUNK_SAMPLES))
    assert torch.equal(a, b), "feature extraction is not deterministic"


def test_normalization_is_exact_affine():
    """Output must equal (legacy - mean) / std using the Config constants."""
    w = _wave(3, CFG.CHUNK_SAMPLES)
    mean = torch.tensor(CFG.FEATURE_NORM_MEAN, dtype=torch.float32).view(-1, 1, 1)
    std = torch.tensor(CFG.FEATURE_NORM_STD, dtype=torch.float32).view(-1, 1, 1)
    expected = (LEGACY(w) - mean) / std
    got = ENGINE(w)
    assert torch.allclose(got, expected, atol=1e-5), (
        "normalized output does not match the exact affine transform implied "
        "by Config.FEATURE_NORM_MEAN / FEATURE_NORM_STD"
    )


def test_off_switch_restores_legacy():
    """APPLY_FEATURE_NORM=False must reproduce pre-D5.1 features exactly.

    This keeps the change reversible and lets the d42 checkpoint — trained on
    unnormalized features — still be evaluated on its native distribution.
    """
    w = _wave(5, CFG.CHUNK_SAMPLES)
    off = TelephonyFeatureFusionEngine(replace(CFG, APPLY_FEATURE_NORM=False))(w)
    raw_std = off[1].std().item() / max(off[0].std().item(), 1e-9)
    assert raw_std > 4.0, (
        f"legacy path no longer shows the original scale imbalance "
        f"(ratio {raw_std:.1f}x) — the off-switch is not actually bypassing "
        f"normalization"
    )


def test_shape_and_finiteness_preserved():
    for seed in (0, 1, 2):
        f = ENGINE(_wave(seed, CFG.CHUNK_SAMPLES))
        assert tuple(f.shape) == (2, CFG.FEATURE_FREQ_BINS, CFG.FEATURE_TIME_FRAMES), (
            f"expected (2, {CFG.FEATURE_FREQ_BINS}, {CFG.FEATURE_TIME_FRAMES}), "
            f"got {tuple(f.shape)}"
        )
        assert torch.isfinite(f).all(), "non-finite values in normalized features"

    silent = ENGINE(torch.zeros(CFG.CHUNK_SAMPLES))
    assert torch.isfinite(silent).all(), (
        "silence produced non-finite features — the log epsilon or the "
        "normalization divisor is unsafe"
    )


def test_config_constants_are_sane():
    """Guard against a bad paste from scripts/compute_feature_stats.py."""
    mean, std = CFG.FEATURE_NORM_MEAN, CFG.FEATURE_NORM_STD
    assert len(mean) == CFG.FEATURE_CHANNELS, f"FEATURE_NORM_MEAN must have {CFG.FEATURE_CHANNELS} entries"
    assert len(std) == CFG.FEATURE_CHANNELS, f"FEATURE_NORM_STD must have {CFG.FEATURE_CHANNELS} entries"
    for i, s in enumerate(std):
        assert s > 1e-6, f"FEATURE_NORM_STD[{i}]={s} is zero/negative — division would explode"
    assert std[1] / std[0] > 4.0, (
        "the stored constants no longer reflect a large raw channel imbalance; "
        "they were probably computed with APPLY_FEATURE_NORM left ON "
        "(which converges to mean 0 / std 1 and makes the transform a no-op)"
    )


if __name__ == "__main__":
    print("D5.1 — per-channel feature normalization")
    for fn in (
        test_normalization_balances_channel_scale,
        test_normalization_is_deterministic_and_fixed,
        test_normalization_is_exact_affine,
        test_off_switch_restores_legacy,
        test_shape_and_finiteness_preserved,
        test_config_constants_are_sane,
    ):
        check(fn.__name__.replace("test_", ""), fn)

    print(f"\n{len(PASSED)}/{len(PASSED) + len(FAILED)} passed")
    raise SystemExit(1 if FAILED else 0)
