"""
D4.2 exit test — locks the strong-augmentation generalization lever WITHOUT
needing the multi-hour retrain or real audio.

    venv/bin/python -m pytest tests/test_augmentation.py -q
    venv/bin/python tests/test_augmentation.py            # no pytest needed

Context: the first honest eval (D4.1) showed the model scored unseen attacks
A07/A10 BELOW real voice — it had memorized the 6 training attacks' spectra.
The fix (D4.2) adds random convolutive channel coloration + a louder noise
floor to the TRAIN-ONLY augmentation so the model can't take that shortcut.
These tests pin the properties that make the lever correct and reproducible:

  1. coloration_reproducible_bounded_nonidentity — same generator seed →
     identical output (reproducible training); it actually changes the signal;
     and the range guard keeps it in [-1, 1] so the downstream μ-law codec
     gets valid input.
  2. coloration_off_switch — max_filters=0 returns the signal untouched (the
     safe getattr fallback that preserves old behavior for callers without the
     Config knobs).
  3. augment_identity_when_disabled — with BOTH stochastic toggles off,
     augment_chunk is the identity even under the strong Config. This is the
     invariant the train/serve skew proof depends on (coloration must live
     under the same master toggle, never leak into the deterministic tail).
  4. config_carries_strong_defaults — Config ships the intended training
     strength (coloration on, 10 dB noise floor); a future accidental revert
     is caught here, not silently in a weak retrain.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config import Config  # noqa: E402
from backend.audio import (  # noqa: E402
    augment_chunk,
    _apply_convolutive_coloration,
)


def _tone(config: Config) -> torch.Tensor:
    """A deterministic speech-ish multi-tone at the model's sample rate."""
    n = config.CHUNK_SAMPLES
    t = torch.linspace(0, config.CHUNK_DURATION_MS / 1000.0, n)
    w = (0.5 * torch.sin(2 * torch.pi * 220 * t)
         + 0.2 * torch.sin(2 * torch.pi * 900 * t))
    return (w / w.abs().max()).float()


def test_coloration_reproducible_bounded_nonidentity() -> None:
    config = Config()
    wave = _tone(config)

    g1 = torch.Generator().manual_seed(123)
    g2 = torch.Generator().manual_seed(123)
    out1 = _apply_convolutive_coloration(wave.clone(), config.SAMPLE_RATE, 3, generator=g1)
    out2 = _apply_convolutive_coloration(wave.clone(), config.SAMPLE_RATE, 3, generator=g2)

    assert torch.equal(out1, out2), "coloration must be reproducible under a fixed seed"
    assert not torch.equal(out1, wave), "coloration must actually re-color the signal"
    assert out1.shape == wave.shape, "coloration must preserve length"
    assert float(out1.abs().max()) <= 1.0 + 1e-6, "range guard failed (μ-law needs [-1,1])"
    assert torch.isfinite(out1).all(), "coloration produced non-finite samples"


def test_coloration_off_switch() -> None:
    config = Config()
    wave = _tone(config)
    g = torch.Generator().manual_seed(0)
    out = _apply_convolutive_coloration(wave.clone(), config.SAMPLE_RATE, 0, generator=g)
    assert torch.equal(out, wave), "max_filters=0 must be the identity (off switch)"


def test_augment_identity_when_disabled() -> None:
    """Both toggles off ⇒ identity, EVEN with the strong Config (skew invariant)."""
    config = Config()
    assert config.AUG_COLOR_MAX_FILTERS >= 1, "precondition: strong config is on"
    wave = _tone(config)
    out = augment_chunk(wave.clone(), config, enable_dropout=False, enable_noise=False)
    assert torch.equal(out, wave), (
        "coloration must sit under the same master toggle as noise; with "
        "stochastic augmentation disabled the train tail must equal the serve tail"
    )


def test_config_carries_strong_defaults() -> None:
    config = Config()
    assert config.AUG_COLOR_MAX_FILTERS == 3, "coloration should be ON for the retrain"
    assert config.AUG_SNR_MIN_DB == 10.0, "noise floor should be widened to 10 dB"
    assert config.AUG_SNR_MAX_DB == 40.0, "noise ceiling unchanged (still see near-clean)"


def _run_all() -> int:
    tests = [
        test_coloration_reproducible_bounded_nonidentity,
        test_coloration_off_switch,
        test_augment_identity_when_disabled,
        test_config_carries_strong_defaults,
    ]
    failures = 0
    for fn in tests:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except AssertionError as exc:
            failures += 1
            print(f"FAIL  {fn.__name__}: {exc}")
        except Exception as exc:
            failures += 1
            print(f"ERROR {fn.__name__}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    return failures


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
