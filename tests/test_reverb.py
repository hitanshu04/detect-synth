"""
D6.4 exit test — locks the acoustic-coupling (room reverb) augmentation.

    venv/bin/python tests/test_reverb.py      # no pytest, no dataset needed

WHY THIS EXISTS — the measured demo failure.
    The live demo plays a call through a phone speaker, across a room, into a
    laptop mic. The model has only seen clean studio audio. Measured on
    ASVspoof PA (real speech through real speaker+room+mic chains, 27 acoustic
    environments), that domain shift makes REAL HUMANS get wrongly flagged 13x
    more often:

        wrongly flagged     clean studio    through a room
        SUSPICIOUS                 1.7%             21.7%
        SYNTHETIC                  0.0%             10.8%

    A detector that calls the presenter a deepfake on stage is a worse demo
    failure than a mediocre EER. Randomised room responses in training make the
    model invariant to the coupling.

A NOTE ON HOW THESE TESTS MEASURE — this cost me twice today.
    Comparing the OUTPUT of two stochastic pipelines does NOT isolate one
    stage: as soon as a probabilistic branch consumes a random draw, the two
    RNG streams diverge and every later stage differs too. A naive diff of
    augment_chunk outputs reported the reverb branch firing 60/60 times at
    p=0.5 — a broken test, not broken code. `branch_rate_matches_probability`
    therefore INSTRUMENTS the function and counts calls, which is the only
    honest way to measure a probabilistic stage.
"""
from __future__ import annotations

import os
import sys
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import backend.audio as A                    # noqa: E402
from backend.config import Config            # noqa: E402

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


def _sig(n=8000, seed=0):
    return torch.randn(n, generator=torch.Generator().manual_seed(seed)) * 0.1


def test_default_is_off():
    """Every lever this project adds is opt-in; a default-on augmentation would
    silently change the training distribution for anyone who did not ask."""
    assert CFG.AUG_REVERB_PROB == 0.0, (
        f"AUG_REVERB_PROB default is {CFG.AUG_REVERB_PROB}, expected 0.0 (off)"
    )
    calls = {"n": 0}
    orig = A._apply_room_reverb
    A._apply_room_reverb = lambda *a, **k: (calls.__setitem__("n", calls["n"] + 1), orig(*a, **k))[1]
    try:
        g = torch.Generator().manual_seed(0)
        for _ in range(50):
            A.augment_chunk(_sig(), CFG, generator=g)
    finally:
        A._apply_room_reverb = orig
    assert calls["n"] == 0, f"reverb fired {calls['n']} times with the default config"


def test_branch_rate_matches_probability():
    """Count CALLS, never diff outputs — see the module docstring."""
    orig = A._apply_room_reverb
    for prob, lo, hi in ((0.25, 0.15, 0.35), (0.5, 0.40, 0.60), (1.0, 1.0, 1.0)):
        calls = {"n": 0}
        A._apply_room_reverb = lambda *a, **k: (calls.__setitem__("n", calls["n"] + 1), orig(*a, **k))[1]
        try:
            cfg = replace(CFG, AUG_REVERB_PROB=prob)
            g = torch.Generator().manual_seed(0)
            N = 300
            for _ in range(N):
                A.augment_chunk(_sig(), cfg, generator=g)
        finally:
            A._apply_room_reverb = orig
        rate = calls["n"] / N
        assert lo <= rate <= hi, (
            f"at AUG_REVERB_PROB={prob} the branch fired {rate:.2%}, "
            f"expected within [{lo:.0%}, {hi:.0%}]"
        )


def test_actually_produces_reflections():
    """A single impulse must come back with a decaying tail AFTER it.

    This is what distinguishes real convolution from any transform that merely
    perturbs the signal — if reverb were silently a no-op or a gain change,
    the post-impulse energy would be ~0 and this fails.
    """
    imp = torch.zeros(8000)
    imp[100] = 1.0
    out = A._apply_room_reverb(imp, 16000, generator=torch.Generator().manual_seed(1))
    head = float(out[:200].pow(2).sum())
    tail = float(out[200:].pow(2).sum())
    assert tail / max(head, 1e-9) > 0.02, (
        f"post-impulse energy ratio {tail / max(head, 1e-9):.4f} — no reflections, "
        f"so this is not behaving as a room impulse response"
    )


def test_output_stays_in_mulaw_valid_range():
    """preprocess_chunk feeds mu-law next, which expects [-1, 1]."""
    g = torch.Generator().manual_seed(2)
    for seed in range(8):
        out = A._apply_room_reverb(_sig(seed=seed), 16000, generator=g)
        assert torch.isfinite(out).all(), "non-finite samples after reverb"
        assert float(out.abs().max()) <= 1.0 + 1e-6, (
            f"peak {out.abs().max():.3f} exceeds 1.0 — mu-law would clip"
        )


def test_reproducible_with_seed():
    """Training must be reproducible; a seeded generator must fully determine it."""
    a = A._apply_room_reverb(_sig(), 16000, generator=torch.Generator().manual_seed(7))
    b = A._apply_room_reverb(_sig(), 16000, generator=torch.Generator().manual_seed(7))
    assert torch.equal(a, b), "same seed produced different reverb"


def test_excluded_from_feature_fingerprint():
    """An augmentation strength is an ops knob, not a feature-distribution
    parameter (D5.4). If it invalidated checkpoints, tuning the demo would
    raise a spurious mismatch alarm and teach the operator to ignore real ones."""
    assert CFG.feature_fingerprint() == replace(
        CFG, AUG_REVERB_PROB=0.75
    ).feature_fingerprint(), "AUG_REVERB_PROB must not change the feature fingerprint"


def test_length_preserved():
    """Convolution must not shift or lengthen the chunk; the feature grid and
    the rolling context buffer both assume an exact sample count."""
    for n in (4000, 8000, 16000):
        out = A._apply_room_reverb(torch.randn(n) * 0.1, 16000,
                                   generator=torch.Generator().manual_seed(0))
        assert out.shape[-1] == n, f"length {out.shape[-1]} != input {n}"


if __name__ == "__main__":
    print("D6.4 — acoustic-coupling (room reverb) augmentation")
    for fn in (
        test_default_is_off,
        test_branch_rate_matches_probability,
        test_actually_produces_reflections,
        test_output_stays_in_mulaw_valid_range,
        test_reproducible_with_seed,
        test_excluded_from_feature_fingerprint,
        test_length_preserved,
    ):
        check(fn.__name__.replace("test_", ""), fn)

    print(f"\n{len(PASSED)}/{len(PASSED) + len(FAILED)} passed")
    raise SystemExit(1 if FAILED else 0)
