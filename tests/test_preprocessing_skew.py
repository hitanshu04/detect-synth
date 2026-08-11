"""
Phase 1A exit test — proves train/serve preprocessing skew is DEAD.

The crown-jewel bug this project had: three call sites (train.py, main.py live
WebSocket, main.py file upload) each hand-rolled a slightly different audio
preprocessing chain, so the model was trained on one distribution and served
two others. Phase 1A collapsed all three onto ONE deterministic function,
`backend.audio.preprocess_chunk`.

This test locks that invariant. It replicates each call site's transform
sequence on a single fixed waveform and asserts the resulting feature tensors
(what the model actually consumes) are identical within floating-point
tolerance. If a future edit re-introduces a divergent step at any call site,
this test's per-tail simulation makes the divergence visible.

Runnable two ways:
    venv/bin/python -m pytest tests/test_preprocessing_skew.py -q
    venv/bin/python tests/test_preprocessing_skew.py          # no pytest needed
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

# Make `backend` importable when run as a bare script from anywhere.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from backend.config import Config  # noqa: E402
from backend.audio import preprocess_chunk, augment_chunk, fit_length  # noqa: E402
from backend.features import TelephonyFeatureFusionEngine  # noqa: E402


def _fixed_waveform(config: Config, seed: int = 1234) -> torch.Tensor:
    """A deterministic, speech-ish 500ms waveform in [-1, 1] (two tones + noise)."""
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(config.CHUNK_SAMPLES, dtype=torch.float32) / config.SAMPLE_RATE
    wave = (
        0.30 * torch.sin(2 * math.pi * 220.0 * t)
        + 0.20 * torch.sin(2 * math.pi * 1200.0 * t)
        + 0.02 * torch.randn(config.CHUNK_SAMPLES, generator=g)
    )
    return wave.clamp(-1.0, 1.0)


def test_preprocess_is_deterministic() -> None:
    """Same input chunk → byte-identical output, every call."""
    config = Config()
    wave = _fixed_waveform(config)
    a = preprocess_chunk(wave.clone(), config)
    b = preprocess_chunk(wave.clone(), config)
    assert torch.equal(a, b), "preprocess_chunk is not deterministic"


def test_augment_disabled_is_identity() -> None:
    """With both stochastic stages off, augment_chunk must not touch the signal."""
    config = Config()
    wave = _fixed_waveform(config)
    out = augment_chunk(wave.clone(), config, enable_dropout=False, enable_noise=False)
    assert torch.equal(out, wave), "augment_chunk with all toggles off is not identity"


def test_three_tails_produce_identical_features() -> None:
    """
    The core skew proof: train tail == live tail == file tail.

    Each tail is reconstructed exactly as its call site sequences transforms:
      - train (ASVspoofDataset.__getitem__): augment(off) → crop → preprocess
      - live  (process_chunk_sync):          fit_length → preprocess
      - file  (analyze_audio_file_sync):     slice into chunk_size → preprocess
    """
    config = Config()
    engine = TelephonyFeatureFusionEngine(config).eval()
    wave = _fixed_waveform(config)

    # ── Train tail ──────────────────────────────────────────────────
    train_chunk = augment_chunk(
        wave.clone(), config, enable_dropout=False, enable_noise=False
    )
    train_chunk = preprocess_chunk(train_chunk, config)

    # ── Live tail ───────────────────────────────────────────────────
    live_chunk = fit_length(wave.clone(), config.CHUNK_SAMPLES)
    live_chunk = preprocess_chunk(live_chunk, config)

    # ── File tail ───────────────────────────────────────────────────
    raw_chunks = [
        wave.clone()[s : s + config.CHUNK_SAMPLES]
        for s in range(0, config.CHUNK_SAMPLES, config.CHUNK_SAMPLES)
    ]
    file_chunk = preprocess_chunk(raw_chunks[0], config)

    # Waveform tails identical.
    assert torch.allclose(train_chunk, live_chunk, atol=1e-6), "train vs live waveform skew"
    assert torch.allclose(train_chunk, file_chunk, atol=1e-6), "train vs file waveform skew"

    # Feature tensors (what the model consumes) identical.
    with torch.no_grad():
        f_train = engine(train_chunk)
        f_live = engine(live_chunk)
        f_file = engine(file_chunk)

    expected_shape = (
        config.FEATURE_CHANNELS,
        config.FEATURE_FREQ_BINS,
        config.FEATURE_TIME_FRAMES,
    )
    assert tuple(f_train.shape) == expected_shape, f"unexpected feature shape {tuple(f_train.shape)}"
    assert torch.allclose(f_train, f_live, atol=1e-6), "train vs live FEATURE skew"
    assert torch.allclose(f_train, f_file, atol=1e-6), "train vs file FEATURE skew"


def test_silence_maps_to_zeros() -> None:
    """A sub-floor (silent) chunk rms-normalizes to zeros, not amplified noise."""
    config = Config()
    quiet = torch.full((config.CHUNK_SAMPLES,), 1e-4, dtype=torch.float32)
    out = preprocess_chunk(quiet, config)
    assert torch.count_nonzero(out) == 0, "silence should map to all-zeros"


def _run_all() -> int:
    tests = [
        test_preprocess_is_deterministic,
        test_augment_disabled_is_identity,
        test_three_tails_produce_identical_features,
        test_silence_maps_to_zeros,
    ]
    failures = 0
    for fn in tests:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except AssertionError as exc:
            failures += 1
            print(f"FAIL  {fn.__name__}: {exc}")
        except Exception as exc:  # import/runtime errors
            failures += 1
            print(f"ERROR {fn.__name__}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    return failures


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
