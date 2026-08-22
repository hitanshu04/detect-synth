"""
Phase 1B exit test — proves config SSOT: reported == applied.

Before Phase 1B, backend/main.py hardcoded the verdict thresholds
(0.85/0.70/0.55), the VAD gate (0.35), and the threat-increment (0.60 live /
0.55 file) while Config declared *different* numbers (0.98/0.92/0.70) that were
only ever reported to clients. The server told callers one threshold set and
applied another; MODEL_PRECISION claimed "int8" though serving runs FP32.

This test locks the invariant that classify_verdict's behavior is driven by
Config (so moving a threshold in Config actually moves the decision boundary),
that the honesty fixes hold (precision == fp32, CORS never wildcard+creds), and
that Config.from_env() overrides cleanly.

    venv/bin/python -m pytest tests/test_config_ssot.py -q
    venv/bin/python tests/test_config_ssot.py            # no pytest needed
"""

from __future__ import annotations

import os
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config import Config  # noqa: E402
from backend.main import classify_verdict  # noqa: E402


def test_verdict_reads_config_not_hardcode() -> None:
    """Moving a threshold in Config must move classify_verdict's boundary."""
    cfg = Config()

    # A raw/smoothed score just under SUSPICIOUS is GENUINE...
    just_under = cfg.SUSPICIOUS_THRESHOLD - 0.01
    verdict, _ = classify_verdict(just_under, just_under, 0, cfg)
    assert verdict == "GENUINE", verdict

    # ...and just over (with raw over its gate) is SUSPICIOUS.
    just_over = cfg.SUSPICIOUS_THRESHOLD + 0.01
    verdict, _ = classify_verdict(cfg.SUSPICIOUS_RAW_THRESHOLD, just_over, 0, cfg)
    assert verdict == "SUSPICIOUS", verdict

    # If the boundary were hardcoded, a config with an absurd threshold would
    # NOT change the result. Prove it does change.
    strict = replace(cfg, SUSPICIOUS_THRESHOLD=0.999, SUSPICIOUS_RAW_THRESHOLD=0.999)
    verdict, _ = classify_verdict(0.60, 0.60, 0, strict)
    assert verdict == "GENUINE", f"threshold not read from config: {verdict}"


def test_full_verdict_ladder() -> None:
    """Each rung of the ladder fires under the config-defined conditions."""
    cfg = Config()

    # EMERGENCY needs smoothed ≥ emergency AND consec ≥ emergency_consecutive.
    v, lvl = classify_verdict(
        cfg.EMERGENCY_THRESHOLD, cfg.EMERGENCY_THRESHOLD, cfg.EMERGENCY_CONSECUTIVE, cfg
    )
    assert (v, lvl) == ("EMERGENCY", "EMERGENCY"), (v, lvl)

    # SYNTHETIC: smoothed ≥ synthetic, consec ≥ synthetic_consecutive but
    # below emergency's consecutive requirement.
    v, lvl = classify_verdict(
        cfg.SYNTHETIC_THRESHOLD, cfg.SYNTHETIC_THRESHOLD, cfg.SYNTHETIC_CONSECUTIVE, cfg
    )
    assert v == "SYNTHETIC", (v, lvl)

    # GENUINE: everything below.
    v, lvl = classify_verdict(0.0, 0.0, 0, cfg)
    assert (v, lvl) == ("GENUINE", "SECURE"), (v, lvl)


def test_precision_is_truthful() -> None:
    """MODEL_PRECISION must report fp32 (what actually runs), never int8."""
    assert Config().MODEL_PRECISION == "fp32"


def test_cors_never_wildcard_with_credentials() -> None:
    """The browser-invalid combo (allow_origins=['*'] + credentials) is banned."""
    cfg = Config()
    if cfg.CORS_ALLOW_CREDENTIALS:
        assert "*" not in cfg.CORS_ALLOW_ORIGINS, "wildcard origin with credentials on"


def test_from_env_overrides_then_restores() -> None:
    """from_env() applies env overrides; absent env reproduces defaults."""
    # Absent env → defaults.
    base = Config.from_env()
    assert base.VAD_THRESHOLD == Config().VAD_THRESHOLD

    # Present env → override wins, with correct types.
    os.environ["VAD_THRESHOLD"] = "0.5"
    os.environ["PORT"] = "9999"
    os.environ["CORS_ALLOW_ORIGINS"] = "https://a.com,https://b.com"
    os.environ["CORS_ALLOW_CREDENTIALS"] = "false"
    try:
        cfg = Config.from_env()
        assert abs(cfg.VAD_THRESHOLD - 0.5) < 1e-9, cfg.VAD_THRESHOLD
        assert cfg.PORT == 9999, cfg.PORT
        assert cfg.CORS_ALLOW_ORIGINS == ("https://a.com", "https://b.com")
        assert cfg.CORS_ALLOW_CREDENTIALS is False
    finally:
        for k in ("VAD_THRESHOLD", "PORT", "CORS_ALLOW_ORIGINS", "CORS_ALLOW_CREDENTIALS"):
            os.environ.pop(k, None)


def test_from_env_bad_value_falls_back() -> None:
    """A malformed numeric env var falls back to default, doesn't crash."""
    os.environ["VAD_THRESHOLD"] = "not-a-number"
    try:
        cfg = Config.from_env()
        assert cfg.VAD_THRESHOLD == Config().VAD_THRESHOLD
    finally:
        os.environ.pop("VAD_THRESHOLD", None)


def _run_all() -> int:
    tests = [
        test_verdict_reads_config_not_hardcode,
        test_full_verdict_ladder,
        test_precision_is_truthful,
        test_cors_never_wildcard_with_credentials,
        test_from_env_overrides_then_restores,
        test_from_env_bad_value_falls_back,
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
