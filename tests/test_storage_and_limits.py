"""
Phase 8 exit test — the audit trail and the boundary limits.

Covers three defects fixed in D8.2/D8.3/D8.4:

  * POST /api/v1/analyze read the ENTIRE upload into memory before checking
    anything. It had a minimum size check and no maximum, so a single large
    request could exhaust the container — while the streaming path had been
    bounded all along (MAX_CONNECTIONS, MAX_SESSION_SEC, MAX_FRAME_BYTES).
  * Nothing authenticated or rate-limited the expensive endpoint, which is a
    contradiction in a security product the moment it is exposed.
  * A verdict existed only in a browser tab and died with it, so "show me that
    call" had no answer.

Dataset-free and network-free by design, like every other suite here, so CI
runs it without ASVspoof and without starting a server.

    python tests/test_storage_and_limits.py
"""

from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.config import Config           # noqa: E402
from backend.storage import CallHistory     # noqa: E402


# ─── helpers ──────────────────────────────────────────────────────

def _history() -> tuple[CallHistory, str]:
    path = tempfile.mktemp(suffix=".db")
    return CallHistory(path), path


def _record(h: CallHistory, sid: str, verdict: str = "SUSPICIOUS", source: str = "file"):
    return h.record_call(
        session_id=sid, source=source,
        filename="clip.wav" if source == "file" else None,
        duration_ms=21744.0, total_chunks=43, speech_chunks=41,
        call_mean=0.2543, peak_score=0.5905, verdict=verdict,
        alert_level="ELEVATED", scoring_mode="fused", channel_profile="corpus",
        chunk_scores=[(1, 0.12, True), (2, 0.44, True), (3, 0.0, False)],
        evidence_regions=[{"chunk_index": 39, "t_start_ms": 19000.0,
                           "t_end_ms": 19500.0, "score": 0.5905}],
    )


# ─── limits are configured, not hardcoded ─────────────────────────

def test_upload_cap_exists_and_is_env_overridable():
    """The cap must be a Config value — a literal in the endpoint is how the
    minimum-only check survived as long as it did."""
    cfg = Config()
    assert cfg.MAX_UPLOAD_BYTES > 0, "no upload ceiling configured"
    os.environ["MAX_UPLOAD_BYTES"] = "12345"
    try:
        assert Config.from_env().MAX_UPLOAD_BYTES == 12345, "env override ignored"
    finally:
        del os.environ["MAX_UPLOAD_BYTES"]


def test_auth_and_rate_limit_default_to_off():
    """Local dev and this suite must run with no secret. A default key in
    source would ship, never be rotated, and read as security while giving
    none — so empty MUST mean disabled."""
    cfg = Config()
    assert cfg.API_KEY == "", "a default API key is shipped in source"
    os.environ["API_KEY"] = "k"
    try:
        assert Config.from_env().API_KEY == "k", "API_KEY not env-overridable"
    finally:
        del os.environ["API_KEY"]


def test_rate_limiter_allows_then_blocks():
    from backend.main import _RateLimiter
    rl = _RateLimiter()
    assert all(rl.allow("1.2.3.4", 3) for _ in range(3)), "blocked inside budget"
    assert not rl.allow("1.2.3.4", 3), "did not block past budget"
    assert rl.allow("5.6.7.8", 3), "one client's budget affected another"


def test_rate_limiter_disabled_at_zero():
    """0 must mean off, or the test suite and local runs would throttle."""
    from backend.main import _RateLimiter
    rl = _RateLimiter()
    assert all(rl.allow("1.2.3.4", 0) for _ in range(500)), "0 did not disable"


# ─── the audit trail ──────────────────────────────────────────────

def test_records_and_reads_back_a_call():
    h, path = _history()
    try:
        assert _record(h, "s1"), "record_call reported failure"
        calls = h.list_calls()
        assert len(calls) == 1, f"expected 1 call, got {len(calls)}"
        detail = h.get_call("s1")
        assert detail is not None, "recorded call could not be read back"
        assert len(detail["chunks"]) == 3, "chunk scores not persisted"
        assert len(detail["evidence_regions"]) == 1, "evidence not persisted"
        assert detail["verdict"] == "SUSPICIOUS"
    finally:
        os.path.exists(path) and os.remove(path)


def test_both_paths_share_one_table():
    """D7.10 parity is about the CONTRACT. A live call and an upload are both
    calls and must be queryable together, not from two shapes."""
    h, path = _history()
    try:
        _record(h, "live-1", source="live")
        _record(h, "file-1", source="file")
        sources = {c["source"] for c in h.list_calls()}
        assert sources == {"live", "file"}, f"paths diverged: {sources}"
    finally:
        os.path.exists(path) and os.remove(path)


def test_verdict_filter_and_stats():
    h, path = _history()
    try:
        _record(h, "a", verdict="GENUINE")
        _record(h, "b", verdict="SUSPICIOUS")
        _record(h, "c", verdict="EMERGENCY")
        assert len(h.list_calls(verdict="GENUINE")) == 1, "verdict filter wrong"
        st = h.stats()
        assert st["calls_recorded"] == 3, st
        assert st["calls_flagged"] == 2, f"GENUINE counted as flagged: {st}"
    finally:
        os.path.exists(path) and os.remove(path)


def test_missing_call_returns_none_not_raises():
    h, path = _history()
    try:
        assert h.get_call("nope") is None, "missing call should be None"
    finally:
        os.path.exists(path) and os.remove(path)


def test_disabled_when_path_empty():
    """Ephemeral runs and CI must need no file on disk."""
    h = CallHistory("")
    assert h.enabled is False
    assert h.list_calls() == [], "disabled history returned rows"
    assert h.get_call("x") is None
    assert h.stats() == {"enabled": False}
    assert _record(h, "s") is False, "disabled history claimed a write"


def test_history_failure_never_raises():
    """History is worth less than the detector, so it is the part allowed to
    fail. An unwritable path must degrade, not take down inference."""
    h = CallHistory("/nonexistent-root-dir/nope/detectsynth.db")
    assert h.enabled is False, "unwritable path should disable, not crash"
    assert _record(h, "s") is False
    assert h.list_calls() == []


def test_cascade_delete_leaves_no_orphans():
    """Foreign keys must actually be enforced — SQLite ignores them unless
    PRAGMA foreign_keys is ON for the connection."""
    import sqlite3
    h, path = _history()
    try:
        _record(h, "s1")
        conn = sqlite3.connect(path)
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("DELETE FROM sessions WHERE id = 's1'")
        conn.commit()
        left = conn.execute(
            "SELECT COUNT(*) FROM chunk_scores WHERE session_id='s1'"
        ).fetchone()[0]
        orphan_ev = conn.execute(
            "SELECT COUNT(*) FROM evidence_regions WHERE session_id='s1'"
        ).fetchone()[0]
        conn.close()
        assert left == 0, f"{left} orphaned chunk rows survived the delete"
        assert orphan_ev == 0, f"{orphan_ev} orphaned evidence rows survived"
    finally:
        os.path.exists(path) and os.remove(path)


def _run_all() -> int:
    tests = [
        test_upload_cap_exists_and_is_env_overridable,
        test_auth_and_rate_limit_default_to_off,
        test_rate_limiter_allows_then_blocks,
        test_rate_limiter_disabled_at_zero,
        test_records_and_reads_back_a_call,
        test_both_paths_share_one_table,
        test_verdict_filter_and_stats,
        test_missing_call_returns_none_not_raises,
        test_disabled_when_path_empty,
        test_history_failure_never_raises,
        test_cascade_delete_leaves_no_orphans,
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
