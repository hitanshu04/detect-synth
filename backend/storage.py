"""
Call history — DECISION.md D8.4

WHY THIS EXISTS AT ALL. DetectSynth accuses callers of being synthetic. When
it does, the obligation that follows is "show me that call": what the score
was, when it escalated, which moments drove it. Until now that evidence lived
only in a browser tab and died when the tab closed, which is not an acceptable
property for a security product. This is the audit trail, and that is its
whole justification — not "projects have databases".

WHY SQLITE. One process writes a handful of rows at the end of each call, and
reads are a short list plus one detail view. That is a single-writer, low-
volume workload. Postgres would add a container, a driver dependency and a
connection pool to serve concurrency that does not exist here. SQLite ships in
the standard library and gives the same schema, indexes and foreign keys.

WHY WRITES HAPPEN AT THE END OF A CALL, NOT PER CHUNK. The live path has a
500 ms real-time budget and p99 already at 134 ms. Putting a disk write inside
that loop would spend latency budget on bookkeeping. Chunk scores accumulate
in memory and are committed once, in a single transaction, when the call ends.

DEGRADED, NEVER FATAL. Every public function swallows and logs its errors.
A full disk or a read-only volume must not take down inference — history is
worth less than the detector, so it is the part allowed to fail.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator, Optional

logger = logging.getLogger("detectsynth.storage")

# ─── Schema ───────────────────────────────────────────────────────
# `chunk_scores` and `evidence_regions` cascade from `sessions`, so deleting a
# call cannot strand its detail rows. `verdict` and `started_at` are indexed
# because the only two queries are "recent calls" and "recent flagged calls".
_SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS sessions (
    id              TEXT PRIMARY KEY,
    source          TEXT    NOT NULL,          -- 'live' | 'file'
    filename        TEXT,                      -- NULL for live calls
    started_at      TEXT    NOT NULL,          -- ISO-8601 UTC
    duration_ms     REAL    NOT NULL,
    total_chunks    INTEGER NOT NULL,
    speech_chunks   INTEGER NOT NULL,
    call_mean       REAL    NOT NULL,
    peak_score      REAL    NOT NULL,
    verdict         TEXT    NOT NULL,
    alert_level     TEXT    NOT NULL,
    scoring_mode    TEXT    NOT NULL,          -- 'fused' | 'single-model'
    channel_profile TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS chunk_scores (
    session_id  TEXT    NOT NULL,
    chunk_index INTEGER NOT NULL,
    raw_score   REAL    NOT NULL,
    is_speech   INTEGER NOT NULL,
    PRIMARY KEY (session_id, chunk_index),
    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS evidence_regions (
    session_id  TEXT    NOT NULL,
    chunk_index INTEGER NOT NULL,
    t_start_ms  REAL    NOT NULL,
    t_end_ms    REAL    NOT NULL,
    score       REAL    NOT NULL,
    PRIMARY KEY (session_id, chunk_index),
    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_sessions_started ON sessions(started_at DESC);
CREATE INDEX IF NOT EXISTS idx_sessions_verdict ON sessions(verdict);
"""


class CallHistory:
    """Persistence for completed calls. Disabled when `db_path` is empty."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path or ""
        self.enabled = bool(self.db_path)
        # SQLite connections are not safe to share across threads, and this is
        # reached from both the upload thread pool and the WebSocket loop. One
        # short-lived connection per operation, serialised by this lock, is the
        # simplest correct answer at this write volume.
        self._lock = threading.Lock()
        if not self.enabled:
            logger.info("Call history disabled (DB_PATH empty)")
            return
        try:
            parent = os.path.dirname(os.path.abspath(self.db_path))
            if parent:
                os.makedirs(parent, exist_ok=True)
            with self._connect() as conn:
                conn.executescript(_SCHEMA)
            logger.info(f"Call history ready at {self.db_path}")
        except Exception:
            logger.warning(
                "Call history could not be initialised; continuing without it. "
                "Inference is unaffected.",
                exc_info=True,
            )
            self.enabled = False

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            yield conn
            conn.commit()
        finally:
            conn.close()

    # ─── Write ────────────────────────────────────────────────────

    def record_call(
        self,
        *,
        session_id: str,
        source: str,
        filename: Optional[str],
        duration_ms: float,
        total_chunks: int,
        speech_chunks: int,
        call_mean: float,
        peak_score: float,
        verdict: str,
        alert_level: str,
        scoring_mode: str,
        channel_profile: str,
        chunk_scores: list[tuple[int, float, bool]],
        evidence_regions: list[dict[str, Any]],
    ) -> bool:
        """Commit one finished call. Returns True if it was stored."""
        if not self.enabled:
            return False
        try:
            with self._lock, self._connect() as conn:
                conn.execute(
                    """INSERT OR REPLACE INTO sessions
                       (id, source, filename, started_at, duration_ms,
                        total_chunks, speech_chunks, call_mean, peak_score,
                        verdict, alert_level, scoring_mode, channel_profile)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        session_id, source, filename,
                        datetime.now(timezone.utc).isoformat(),
                        round(duration_ms, 1), total_chunks, speech_chunks,
                        round(call_mean, 6), round(peak_score, 6),
                        verdict, alert_level, scoring_mode, channel_profile,
                    ),
                )
                conn.executemany(
                    """INSERT OR REPLACE INTO chunk_scores
                       (session_id, chunk_index, raw_score, is_speech)
                       VALUES (?,?,?,?)""",
                    [(session_id, i, round(s, 6), int(sp))
                     for i, s, sp in chunk_scores],
                )
                conn.executemany(
                    """INSERT OR REPLACE INTO evidence_regions
                       (session_id, chunk_index, t_start_ms, t_end_ms, score)
                       VALUES (?,?,?,?,?)""",
                    [(session_id, r["chunk_index"], r["t_start_ms"],
                      r["t_end_ms"], r["score"]) for r in evidence_regions],
                )
            return True
        except Exception:
            logger.warning(
                f"Could not record call {session_id}; inference unaffected.",
                exc_info=True,
            )
            return False

    # ─── Read ─────────────────────────────────────────────────────

    def list_calls(self, limit: int = 50, verdict: Optional[str] = None) -> list[dict]:
        """Most recent calls first. `verdict` filters to one tier."""
        if not self.enabled:
            return []
        try:
            with self._lock, self._connect() as conn:
                if verdict:
                    rows = conn.execute(
                        "SELECT * FROM sessions WHERE verdict = ? "
                        "ORDER BY started_at DESC LIMIT ?",
                        (verdict, limit),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT * FROM sessions ORDER BY started_at DESC LIMIT ?",
                        (limit,),
                    ).fetchall()
            return [dict(r) for r in rows]
        except Exception:
            logger.warning("Could not list calls.", exc_info=True)
            return []

    def get_call(self, session_id: str) -> Optional[dict]:
        """One call with its chunk scores and evidence regions, or None."""
        if not self.enabled:
            return None
        try:
            with self._lock, self._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM sessions WHERE id = ?", (session_id,)
                ).fetchone()
                if row is None:
                    return None
                call = dict(row)
                call["chunks"] = [
                    dict(r) for r in conn.execute(
                        "SELECT chunk_index, raw_score, is_speech FROM chunk_scores "
                        "WHERE session_id = ? ORDER BY chunk_index",
                        (session_id,),
                    ).fetchall()
                ]
                call["evidence_regions"] = [
                    dict(r) for r in conn.execute(
                        "SELECT chunk_index, t_start_ms, t_end_ms, score "
                        "FROM evidence_regions WHERE session_id = ? "
                        "ORDER BY score DESC",
                        (session_id,),
                    ).fetchall()
                ]
            return call
        except Exception:
            logger.warning(f"Could not read call {session_id}.", exc_info=True)
            return None

    def stats(self) -> dict:
        """Counts for /metrics and /health. Cheap; both are polled."""
        if not self.enabled:
            return {"enabled": False}
        try:
            with self._lock, self._connect() as conn:
                total = conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
                flagged = conn.execute(
                    "SELECT COUNT(*) FROM sessions WHERE verdict NOT IN "
                    "('GENUINE','INSUFFICIENT_EVIDENCE')"
                ).fetchone()[0]
            return {"enabled": True, "calls_recorded": total, "calls_flagged": flagged}
        except Exception:
            logger.warning("Could not read history stats.", exc_info=True)
            return {"enabled": True, "error": "unavailable"}
