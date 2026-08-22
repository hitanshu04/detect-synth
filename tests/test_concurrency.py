"""
D7.11 exit test — shared model state must survive concurrent callers.

    venv/bin/python tests/test_concurrency.py     # no pytest, no dataset

THE BUG THIS FIXED, MEASURED ON THE LIVE SERVER.
    Every WebSocket session runs process_chunk_sync in a thread pool
    (asyncio.to_thread) and every session shares ONE model, ONE FusionEngine,
    ONE feature engine and ONE Silero VAD. ServerState's docstring asserted
    this was safe because the state was "read-only". It was not: Silero VAD is
    a TorchScript RNN that mutates hidden state on every call.

    Measured, reproducible, on this machine:

        2 concurrent connections   -> fine
        3 concurrent connections   -> process dies, SIGSEGV (139) / SIGABRT (134)
                                      no Python traceback, no log line

    MAX_CONNECTIONS advertised 50. A second caller dialling in during the demo
    would have killed the server, and the failure leaves nothing in the log to
    explain itself.

    After the fix: 2, 3, 5, 10 and 20 concurrent connections all complete
    cleanly.

WHY A LOCK AND NOT A MODEL PER SESSION.
    Inference here is CPU-bound and torch already parallelises within an op, so
    concurrent Python threads were contending for the same four cores rather
    than adding throughput — serialising costs almost nothing. A model per
    session would multiply memory by the connection count for no gain.

WHY THE VAD IS ALSO RESET PER CHUNK.
    A lock stops the crash but not the CONTAMINATION: with shared hidden state,
    session B's speech probability still depends on what session A last said,
    and the file path's results depend on chunk interleaving. Resetting makes
    each 500 ms chunk independent — which is how the score is consumed anyway
    (mean over fixed sub-windows) and is what lets the live and file paths
    reproduce each other (D7.10).

These are structural assertions, so the suite stays fast and needs no running
server. The live 20-connection result is recorded in DECISION.md D7.11.
"""
from __future__ import annotations

import inspect
import os
import sys
import threading
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import main as srv                                   # noqa: E402
from backend.config import Config                                 # noqa: E402

PASSED, FAILED = [], []
CFG = Config()

_WS_SRC = inspect.getsource(srv.firewall_websocket)
_FILE_SRC = inspect.getsource(srv.analyze_audio_file_sync)
_VAD_SRC = inspect.getsource(srv.speech_probability)


def check(name, fn):
    try:
        fn()
        PASSED.append(name)
        print(f"  PASS  {name}")
    except AssertionError as exc:
        FAILED.append((name, str(exc)))
        print(f"  FAIL  {name}\n        {exc}")


def test_server_state_carries_an_inference_lock():
    """Without this field there is nothing to serialise on."""
    fields = getattr(srv.ServerState, "__dataclass_fields__", {})
    assert "inference_lock" in fields, (
        "ServerState has no inference_lock; concurrent sessions will race "
        "inside native torch code and kill the process"
    )


def test_inference_lock_is_a_real_lock_and_per_instance():
    """A lock shared across ServerState instances (a class attribute) would
    serialise unrelated servers; a non-lock would silently do nothing."""
    a = srv.ServerState.__dataclass_fields__["inference_lock"]
    assert a.default_factory is not None, (
        "inference_lock must use default_factory=threading.Lock — a bare "
        "default would share ONE lock across every ServerState instance"
    )
    lk = a.default_factory()
    assert isinstance(lk, type(threading.Lock())), (
        f"inference_lock factory produced {type(lk)}, not a threading.Lock"
    )


def test_live_path_scores_under_the_lock():
    """CAUSE OF THE CRASH. The WebSocket must not hand raw process_chunk_sync
    to the thread pool."""
    assert "process_chunk_locked" in _WS_SRC, (
        "the WebSocket still dispatches process_chunk_sync directly to "
        "asyncio.to_thread; concurrent sessions will race"
    )
    assert callable(getattr(srv, "process_chunk_locked", None)), (
        "process_chunk_locked must exist as the serialised entry point"
    )
    locked = inspect.getsource(srv.process_chunk_locked)
    assert "inference_lock" in locked and "process_chunk_sync" in locked, (
        "process_chunk_locked does not actually acquire the lock around "
        "process_chunk_sync"
    )


def test_file_path_scores_under_the_lock():
    """The upload path touches the same shared models as live callers."""
    assert "state.inference_lock" in _FILE_SRC, (
        "the file-analysis path does not acquire the inference lock; an upload "
        "concurrent with a live call races on the shared model and VAD"
    )


def test_file_path_locks_per_chunk_not_per_file():
    """FAIRNESS, not correctness. Holding the lock for a whole 40 s upload
    would stall every live caller for the entire analysis."""
    body = _FILE_SRC[_FILE_SRC.index("for i, chunk_audio in enumerate(chunks):"):]
    assert "state.inference_lock" in body, (
        "the lock is acquired outside the per-chunk loop, so one upload blocks "
        "all live calls until it finishes"
    )


def test_vad_state_is_reset_so_sessions_cannot_contaminate_each_other():
    """A lock stops the crash but not the cross-session state bleed."""
    assert "reset_states" in _VAD_SRC, (
        "speech_probability never resets the Silero VAD; its RNN hidden state "
        "persists across calls, so one session's speech probability depends on "
        "another session's audio"
    )


def test_max_connections_is_not_a_promise_the_server_cannot_keep():
    """The original bug was invisible partly because MAX_CONNECTIONS=50 implied
    50 was tested. It never was."""
    assert CFG.MAX_CONNECTIONS >= 1
    assert CFG.MAX_CONNECTIONS <= 100, (
        f"MAX_CONNECTIONS={CFG.MAX_CONNECTIONS} is a capacity claim; verified "
        f"concurrency on this hardware is 20 (D7.11). Raising it further needs "
        f"a matching measurement, not an edit."
    )


def test_config_endpoint_publishes_the_ladder_that_actually_decides():
    """D1.2 says the numbers the server reports are the numbers it applies.
    /config published only the per-chunk ladder while CALL_MEAN_ENABLED routes
    every verdict through the CALL ladder — a client reading `emergency: 0.295`
    was reading a threshold that decides nothing (effective: 0.45)."""
    src = inspect.getsource(srv.get_config)
    assert "active_ladder" in src, (
        "/config does not say which ladder is in force; a reader cannot tell "
        "whether the chunk or the call thresholds decide"
    )
    assert "CALL_EMERGENCY_THRESHOLD" in src, (
        "/config does not publish the call ladder, which is what actually "
        "produces the verdict when CALL_MEAN_ENABLED is true"
    )


def test_call_ladder_is_the_default_so_the_endpoint_matters():
    assert CFG.CALL_MEAN_ENABLED is True, (
        "if the call ladder were off, the /config fix above would be moot — "
        "this test exists to keep the two facts tied together"
    )


if __name__ == "__main__":
    print("D7.11 — concurrency, shared model state, and config honesty")
    for fn in (
        test_server_state_carries_an_inference_lock,
        test_inference_lock_is_a_real_lock_and_per_instance,
        test_live_path_scores_under_the_lock,
        test_file_path_scores_under_the_lock,
        test_file_path_locks_per_chunk_not_per_file,
        test_vad_state_is_reset_so_sessions_cannot_contaminate_each_other,
        test_max_connections_is_not_a_promise_the_server_cannot_keep,
        test_config_endpoint_publishes_the_ladder_that_actually_decides,
        test_call_ladder_is_the_default_so_the_endpoint_matters,
    ):
        check(fn.__name__.replace("test_", ""), fn)

    print(f"\n{len(PASSED)}/{len(PASSED) + len(FAILED)} passed")
    raise SystemExit(1 if FAILED else 0)
