"""
D7.1 exit test — locks the SpecAugment shortcut-denial masking.

    venv/bin/python tests/test_spec_augment.py    # no pytest, no dataset needed

WHY THIS EXISTS — the measured failure it counters.
    Four training runs established one pattern: every change that ADDED
    capability made unseen-attack EER worse, and the only change that ever
    helped REMOVED a shortcut.

        d41  baseline                                  31.36%
        d42  + channel coloration (removes shortcut)    24.90%  <- best
        d51  + feature information (adds capability)    26.80%
        d62  + 16 kHz, 2.4x params (adds capability)    29.93%

    d62 showed the mechanism. It scored WORSE THAN CHANCE on four unseen
    neural-waveform attacks (A11 68.03%, A10 76.40%, A12 74.64%, A15) — it
    rated those fakes as MORE genuine than real speech. Those same attacks
    have among the HIGHEST per-band Fisher ratios in the eval set (A11: 4.40
    low / 5.00 high), so the discriminative information was plainly present
    and the model was not using it. Extra capacity bought sharper memorisation
    of the 6 training attacks, and precision on 6 is anti-correlated with
    generalising to 13. Masking random bands makes "memorise where A01-A06
    sit" an unreliable policy.

A NOTE ON HOW THESE TESTS MEASURE.
    test_reverb.py documents why diffing the OUTPUT of two stochastic
    pipelines is invalid: once a probabilistic branch consumes a draw, the RNG
    streams diverge and everything downstream differs. That failure mode does
    NOT apply here, and the distinction is worth being explicit about: these
    tests compare the input and output of a SINGLE call, so there is only one
    RNG stream and a diff genuinely localises what this function changed.
"""
from __future__ import annotations

import os
import sys
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config import Config              # noqa: E402
from backend.features import spec_augment      # noqa: E402

PASSED, FAILED = [], []
CFG = Config()


def check(name, fn):
    try:
        fn()
        PASSED.append(name)
        print(f"  PASS  {name}")
    except AssertionError as exc:
        FAILED.append((name, str(exc)))
        print(f"  FAIL  {name}\n        {exc}")


def _feats(batch=4, seed=0):
    """Normalized-looking features: [B, 2, 64, 32], ~zero-mean/unit-var."""
    g = torch.Generator().manual_seed(seed)
    return torch.randn(batch, CFG.FEATURE_CHANNELS, CFG.FEATURE_FREQ_BINS,
                       CFG.FEATURE_TIME_FRAMES, generator=g)


def _on(**kw):
    return replace(CFG, AUG_SPEC_MASK_PROB=1.0, **kw)


def test_default_is_off():
    """Every lever this project adds is opt-in; a default-on augmentation would
    silently change the training distribution for anyone who did not ask."""
    assert CFG.AUG_SPEC_MASK_PROB == 0.0, (
        f"AUG_SPEC_MASK_PROB default is {CFG.AUG_SPEC_MASK_PROB}, expected 0.0"
    )
    x = _feats()
    out = spec_augment(x, CFG, generator=torch.Generator().manual_seed(0))
    assert torch.equal(out, x), "masking ran with the default (off) config"


def test_branch_rate_matches_probability():
    """Gate fires per SAMPLE at the configured rate.

    A no-op draw is possible (all three widths can come up 0) but has
    probability (1/17)^2 * (1/9) ~= 0.04%, far inside the tolerance below.
    """
    for prob, lo, hi in ((0.25, 0.18, 0.32), (0.5, 0.43, 0.57), (1.0, 0.99, 1.0)):
        cfg = replace(CFG, AUG_SPEC_MASK_PROB=prob)
        g = torch.Generator().manual_seed(0)
        x = _feats(batch=600, seed=1)
        out = spec_augment(x, cfg, generator=g)
        changed = sum(1 for b in range(x.shape[0]) if not torch.equal(out[b], x[b]))
        rate = changed / x.shape[0]
        assert lo <= rate <= hi, (
            f"at AUG_SPEC_MASK_PROB={prob} masking hit {rate:.2%} of samples, "
            f"expected within [{lo:.0%}, {hi:.0%}]"
        )


def test_masks_are_per_sample_not_per_batch():
    """THE MISTAKE THIS GUARDS. One mask reused across the batch collapses
    augmentation diversity to a single draw per step — regularisation becomes
    noise. Distinct samples must receive distinct masks."""
    x = _feats(batch=24, seed=2)
    out = spec_augment(x, _on(), generator=torch.Generator().manual_seed(3))
    # A mask footprint = which (freq, time) cells changed, per sample.
    prints = {tuple((out[b] != x[b]).any(dim=0).flatten().tolist())
              for b in range(x.shape[0])}
    assert len(prints) > 1, (
        "every sample in the batch received an IDENTICAL mask — the draw is "
        "happening once per batch instead of once per sample"
    )


def test_fill_is_per_channel_mean_not_zero():
    """Masking to 0 is only correct while D5.1 normalization is on. With it
    off, 0 sits outside the data range and the 'mask' becomes a hard synthetic
    edge — a brand-new shortcut, which is the opposite of the intent."""
    x = _feats(batch=8, seed=4) * 5.0 + 30.0     # deliberately far from zero
    out = spec_augment(x, _on(), generator=torch.Generator().manual_seed(5))
    for b in range(x.shape[0]):
        diff = out[b] != x[b]
        if not diff.any():
            continue
        for c in range(x.shape[1]):
            if not diff[c].any():
                continue
            vals = out[b, c][diff[c]]
            expect = x[b, c].mean()
            assert torch.allclose(vals, expect.expand_as(vals), atol=1e-4), (
                f"sample {b} channel {c}: masked cells hold "
                f"{vals.unique()[:3].tolist()}, expected the channel mean "
                f"{float(expect):.4f}"
            )


def test_mask_widths_respect_configured_maximum():
    """A mask wider than MAX would destroy signal the config promised to keep."""
    cfg = _on(AUG_SPEC_FREQ_MASK_MAX=8, AUG_SPEC_FREQ_MASK_COUNT=1,
              AUG_SPEC_TIME_MASK_COUNT=0)
    g = torch.Generator().manual_seed(6)
    for _ in range(60):
        x = _feats(batch=1, seed=int(torch.randint(0, 9999, (1,), generator=g)))
        out = spec_augment(x, cfg, generator=g)
        rows = (out[0] != x[0]).any(dim=0).any(dim=-1)   # [freq]
        assert int(rows.sum()) <= 8, (
            f"a frequency mask covered {int(rows.sum())} bins, "
            f"exceeding AUG_SPEC_FREQ_MASK_MAX=8"
        )


def test_masks_are_contiguous_bands():
    """SpecAugment masks a BAND, not scattered bins. Scattered dropout would be
    a different (weaker) regulariser and would not deny reliance on a region."""
    cfg = _on(AUG_SPEC_FREQ_MASK_MAX=16, AUG_SPEC_FREQ_MASK_COUNT=1,
              AUG_SPEC_TIME_MASK_COUNT=0)
    g = torch.Generator().manual_seed(7)
    checked = 0
    for _ in range(40):
        x = _feats(batch=1, seed=int(torch.randint(0, 9999, (1,), generator=g)))
        out = spec_augment(x, cfg, generator=g)
        rows = (out[0] != x[0]).any(dim=0).any(dim=-1).nonzero().flatten()
        if rows.numel() < 2:
            continue
        checked += 1
        span = int(rows[-1]) - int(rows[0]) + 1
        assert span == rows.numel(), (
            f"masked bins {rows.tolist()} are not contiguous "
            f"(span {span} != count {rows.numel()})"
        )
    assert checked > 0, "no multi-bin mask was produced; test proved nothing"


def test_does_not_mutate_input():
    """The caller's tensor may be a cached batch or carry an autograd graph;
    an in-place write would corrupt state the caller still owns."""
    x = _feats(batch=6, seed=8)
    before = x.clone()
    spec_augment(x, _on(), generator=torch.Generator().manual_seed(9))
    assert torch.equal(x, before), "spec_augment modified its input in place"


def test_shape_and_dtype_preserved_both_ranks():
    """Accepts a single [C, F, T] sample and a [B, C, F, T] batch alike; the
    model's first Conv2d has no tolerance for a changed shape."""
    for x in (_feats(batch=3, seed=10), _feats(batch=1, seed=11)[0]):
        out = spec_augment(x, _on(), generator=torch.Generator().manual_seed(12))
        assert out.shape == x.shape, f"shape {out.shape} != input {x.shape}"
        assert out.dtype == x.dtype, f"dtype {out.dtype} != input {x.dtype}"
        assert torch.isfinite(out).all(), "non-finite values after masking"


def test_reproducible_with_seed():
    """Training must be reproducible; a seeded generator must fully determine it."""
    x = _feats(batch=8, seed=13)
    a = spec_augment(x, _on(), generator=torch.Generator().manual_seed(14))
    b = spec_augment(x, _on(), generator=torch.Generator().manual_seed(14))
    assert torch.equal(a, b), "same seed produced different masks"


def test_excluded_from_feature_fingerprint():
    """An augmentation strength is an ops knob, not a feature-distribution
    parameter (D5.4). If it invalidated checkpoints, tuning it would raise a
    spurious mismatch alarm and teach the operator to ignore real ones."""
    for field, value in (
        ("AUG_SPEC_MASK_PROB", 0.5),
        ("AUG_SPEC_FREQ_MASK_MAX", 24),
        ("AUG_SPEC_FREQ_MASK_COUNT", 3),
        ("AUG_SPEC_TIME_MASK_MAX", 12),
        ("AUG_SPEC_TIME_MASK_COUNT", 2),
    ):
        assert CFG.feature_fingerprint() == replace(
            CFG, **{field: value}
        ).feature_fingerprint(), f"{field} must not change the feature fingerprint"


if __name__ == "__main__":
    print("D7.1 — SpecAugment shortcut-denial masking")
    for fn in (
        test_default_is_off,
        test_branch_rate_matches_probability,
        test_masks_are_per_sample_not_per_batch,
        test_fill_is_per_channel_mean_not_zero,
        test_mask_widths_respect_configured_maximum,
        test_masks_are_contiguous_bands,
        test_does_not_mutate_input,
        test_shape_and_dtype_preserved_both_ranks,
        test_reproducible_with_seed,
        test_excluded_from_feature_fingerprint,
    ):
        check(fn.__name__.replace("test_", ""), fn)

    print(f"\n{len(PASSED)}/{len(PASSED) + len(FAILED)} passed")
    raise SystemExit(1 if FAILED else 0)
