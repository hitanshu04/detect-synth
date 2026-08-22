"""
D5.4 exit test — locks the checkpoint / feature-config compatibility guard.

    venv/bin/python tests/test_checkpoint_compat.py      # no pytest needed

WHAT THIS PROTECTS
    Mismatching a checkpoint with the feature distribution it was trained on
    does NOT raise. Measured on d42 after D5.1 introduced normalization: every
    input scored ~0.99, class medians collapsed to 0.9930 vs 0.9920, chunk EER
    reached 54.55% (worse than chance) — and the server logged nothing while
    /health reported "healthy". A silent wrong answer is worse than a crash.

    The guard writes a fingerprint sidecar at train time and compares it at
    load time. These tests pin the properties that make it trustworthy:

      1. fingerprint_changes_with_feature_config — the whole point. Toggling
         normalization, or changing any spectral parameter, must produce a
         different fingerprint or the guard silently passes a mismatch.
      2. fingerprint_stable_for_operational_changes — thresholds and connection
         limits do NOT change what the network sees. If they invalidated a
         checkpoint, every ops tweak would raise a false alarm and the warning
         would be trained away.
      3. norm_constants_only_matter_when_norm_is_on — a pre-D5.1 checkpoint
         never used FEATURE_NORM_MEAN/STD, so those values must not affect its
         fingerprint; otherwise editing an unused constant would invalidate
         historical checkpoints.
      4. missing_sidecar_is_unknown_not_mismatch — checkpoints predating D5.4
         have no sidecar. They must report "no_sidecar", never a false mismatch.
      5. matching_sidecar_verifies / mismatched_sidecar_is_detected — the guard
         actually works in both directions.
      6. fingerprint_is_short_and_deterministic — it goes in filenames and logs.
"""
from __future__ import annotations

import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config import Config                       # noqa: E402
from backend.main import _check_feature_compatibility   # noqa: E402

PASSED, FAILED = [], []


def check(name, fn):
    try:
        fn()
        PASSED.append(name)
        print(f"  PASS  {name}")
    except AssertionError as exc:
        FAILED.append((name, str(exc)))
        print(f"  FAIL  {name}\n        {exc}")


BASE = Config()


def test_fingerprint_changes_with_feature_config():
    base = BASE.feature_fingerprint()
    variants = {
        "APPLY_FEATURE_NORM": replace(BASE, APPLY_FEATURE_NORM=not BASE.APPLY_FEATURE_NORM),
        "N_FFT": replace(BASE, N_FFT=BASE.N_FFT * 2),
        "HOP_LENGTH": replace(BASE, HOP_LENGTH=BASE.HOP_LENGTH * 2),
        "N_MELS": replace(BASE, N_MELS=BASE.N_MELS + 1),
        "N_LFCC": replace(BASE, N_LFCC=BASE.N_LFCC + 1),
        "APPLY_BANDPASS": replace(BASE, APPLY_BANDPASS=not BASE.APPLY_BANDPASS),
        "SAMPLE_RATE": replace(BASE, SAMPLE_RATE=16000),
    }
    for field, cfg in variants.items():
        assert cfg.feature_fingerprint() != base, (
            f"changing {field} did not change the fingerprint — a checkpoint "
            f"trained with a different {field} would load without warning"
        )


def test_fingerprint_stable_for_operational_changes():
    """Ops tuning must never invalidate a checkpoint."""
    base = BASE.feature_fingerprint()
    for field, value in (
        ("EMERGENCY_THRESHOLD", 0.42),
        ("SYNTHETIC_THRESHOLD", 0.11),
        ("SUSPICIOUS_THRESHOLD", 0.09),
        ("VAD_THRESHOLD", 0.9),
        ("MAX_CONNECTIONS", 7),
        ("GRADCAM_THRESHOLD", 0.99),
        ("MODEL_CHECKPOINT_PATH", "weights/other.pth"),
    ):
        cfg = replace(BASE, **{field: value})
        assert cfg.feature_fingerprint() == base, (
            f"changing {field} altered the feature fingerprint. It does not "
            f"change what the network sees, so this would raise false alarms "
            f"and train operators to ignore a real warning."
        )


def test_norm_constants_only_matter_when_norm_is_on():
    off = replace(BASE, APPLY_FEATURE_NORM=False)
    off_edited = replace(off, FEATURE_NORM_MEAN=(1.0, 2.0), FEATURE_NORM_STD=(3.0, 4.0))
    assert off.feature_fingerprint() == off_edited.feature_fingerprint(), (
        "normalization constants changed the fingerprint while normalization "
        "is OFF — editing an unused constant would invalidate every pre-D5.1 "
        "checkpoint"
    )

    on = replace(BASE, APPLY_FEATURE_NORM=True)
    on_edited = replace(on, FEATURE_NORM_STD=(9.9, 9.9))
    assert on.feature_fingerprint() != on_edited.feature_fingerprint(), (
        "normalization constants did NOT change the fingerprint while "
        "normalization is ON — a model trained with different constants would "
        "load silently"
    )


def test_missing_sidecar_is_unknown_not_mismatch():
    with tempfile.TemporaryDirectory() as d:
        ckpt = Path(d) / "model.pth"
        ckpt.write_bytes(b"not-a-real-checkpoint")
        res = _check_feature_compatibility(ckpt, BASE)
    assert res["verified"] is False, "a sidecar-less checkpoint must not verify"
    assert res["reason"] == "no_sidecar", (
        f"expected reason 'no_sidecar', got {res.get('reason')!r} — pre-D5.4 "
        f"checkpoints must read as UNKNOWN, never as a false mismatch"
    )


def test_matching_sidecar_verifies():
    with tempfile.TemporaryDirectory() as d:
        ckpt = Path(d) / "model.pth"
        ckpt.write_bytes(b"x")
        ckpt.with_suffix(".pth.meta.json").write_text(
            json.dumps({"fingerprint": BASE.feature_fingerprint()})
        )
        res = _check_feature_compatibility(ckpt, BASE)
    assert res["verified"] is True, f"matching fingerprint failed to verify: {res}"


def test_mismatched_sidecar_is_detected():
    with tempfile.TemporaryDirectory() as d:
        ckpt = Path(d) / "model.pth"
        ckpt.write_bytes(b"x")
        ckpt.with_suffix(".pth.meta.json").write_text(
            json.dumps({"fingerprint": "deadbeef0000"})
        )
        res = _check_feature_compatibility(ckpt, BASE)
    assert res["verified"] is False, "mismatched fingerprint wrongly verified"
    assert res["reason"] == "mismatch", f"expected 'mismatch', got {res.get('reason')!r}"
    assert res["found"] == "deadbeef0000", "the checkpoint's fingerprint was not reported"


def test_fingerprint_is_short_and_deterministic():
    a, b = BASE.feature_fingerprint(), Config().feature_fingerprint()
    assert a == b, "fingerprint is not deterministic across Config instances"
    assert isinstance(a, str) and 8 <= len(a) <= 16, (
        f"fingerprint should be a short hex string for logs and filenames, got {a!r}"
    )
    summary = BASE.feature_config_summary()
    assert summary["fingerprint"] == a, "summary fingerprint disagrees with the hash"


def test_sidecar_records_the_actual_training_contract():
    """D7.4 — the sidecar must describe the config it was CALLED with, not the
    defaults. A run using --no-feature-norm or --wideband writes a non-default
    contract, and that is exactly when a wrong sidecar does damage."""
    from backend.train import write_feature_sidecar

    for override in (
        # APPLY_FEATURE_NORM=True is the NON-default since D7.7.
        {"APPLY_FEATURE_NORM": True},
        {"SAMPLE_RATE": 16000, "N_MELS": 128, "FEATURE_FREQ_BINS": 128},
    ):
        cfg = replace(BASE, **override)
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "m.pth"
            meta = write_feature_sidecar(ckpt, cfg, seed=42, epochs=20)
            assert meta.exists(), f"no sidecar written for {override}"
            got = json.loads(meta.read_text())["fingerprint"]
            assert got == cfg.feature_fingerprint(), (
                f"sidecar recorded {got}, expected {cfg.feature_fingerprint()} "
                f"for {override}"
            )
            assert got != BASE.feature_fingerprint(), (
                f"sidecar recorded the DEFAULT fingerprint for a non-default "
                f"config {override} — this is the silent-wrong-features bug"
            )


def test_sidecar_survives_an_interrupted_run():
    """D7.4 — THE CRASH PATH. Training writes best weights the instant dev EER
    improves so a crash never loses the best model. The sidecar used to be
    written only after the FINAL epoch, so an interrupted run left a checkpoint
    with no contract — and evaluate.py treats a missing sidecar as 'unknown'
    and falls back to Config() DEFAULTS instead of refusing.

    For a --no-feature-norm run those defaults are the wrong features, which
    reproduces the D5.4 silent failure exactly: confident near-constant scores,
    ~54% EER, nothing logged. This machine rebooted mid-training once already,
    so the path is real. Simulate: save weights, write the sidecar, stop.
    """
    import torch
    from backend.train import write_feature_sidecar

    cfg = replace(BASE, APPLY_FEATURE_NORM=False)
    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "detect_synth.d99.pth"
        # What one best-epoch save does, then the "crash" — nothing after it.
        torch.save({"dummy": torch.zeros(1)}, ckpt)
        write_feature_sidecar(ckpt, cfg, selection_eer_pct=19.0, seed=42)

        meta = ckpt.with_suffix(ckpt.suffix + ".meta.json")
        assert meta.exists(), (
            "interrupted run left a checkpoint with NO sidecar — evaluate.py "
            "would silently fall back to default features"
        )
        status = _check_feature_compatibility(ckpt, cfg)
        assert status["verified"] is True, (
            f"the sidecar from an interrupted run does not verify: {status}"
        )


if __name__ == "__main__":
    print("D5.4 — checkpoint / feature-config compatibility")
    for fn in (
        test_fingerprint_changes_with_feature_config,
        test_fingerprint_stable_for_operational_changes,
        test_norm_constants_only_matter_when_norm_is_on,
        test_missing_sidecar_is_unknown_not_mismatch,
        test_matching_sidecar_verifies,
        test_mismatched_sidecar_is_detected,
        test_fingerprint_is_short_and_deterministic,
        test_sidecar_records_the_actual_training_contract,
        test_sidecar_survives_an_interrupted_run,
    ):
        check(fn.__name__.replace("test_", ""), fn)

    print(f"\n{len(PASSED)}/{len(PASSED) + len(FAILED)} passed")
    raise SystemExit(1 if FAILED else 0)
