"""
D7.10 exit test — the two serving paths must reach the SAME verdict.

    venv/bin/python tests/test_path_parity.py     # no pytest, no dataset

THE BUG THIS FIXED, MEASURED ON A SHIPPED PRESET.
    Driving backend/presets/ai_deepfake_easy.wav through both serving paths
    with fusion enabled produced two different answers:

        WebSocket  (/ws/v1/firewall)   call mean 0.7226  -> EMERGENCY
        Upload     (/api/v1/analyze)   median   0.9887  -> SUSPICIOUS

    Same audio. Same server. Same checkpoint. Three independent causes, each
    of which alone was enough to break the demo:

    1. FUSION WAS BYPASSED. The file path scored with `state.model` — one
       member — while the live path scored through FusionEngine. /health
       reported "fused" the whole time, because it inspects the engine, not
       the path that ignored it.

    2. THRESHOLD/DISTRIBUTION MISMATCH. When fusion is on, the lifespan swaps
       the ladder for FUSION_* thresholds calibrated on the FUSED score
       distribution. The file path then judged single-model scores against
       them: one distribution's scores, another's cut points.

    3. TRAILING-RUN COUNTING. `final_consecutive` reset on every quiet chunk
       and kept whatever survived to the end, so it measured the LAST run of
       threat chunks rather than the longest. One low chunk at the tail
       demoted a spoof the model scored 0.9887 down to SUSPICIOUS.

    4. NO VAD ON THE FILE PATH. The call mean averages SPEECH chunks only.
       The file path had no gate at all, so silence entered the mean and
       pulled it toward whatever silence scores.

WHY A PARITY TEST RATHER THAN FOUR UNIT TESTS.
    Each cause was individually plausible and individually invisible. What was
    observable was that two paths disagreed. Testing the invariant — same
    audio, same verdict — catches this class of bug again regardless of which
    of the two paths drifts, including causes nobody has thought of yet.

    This test asserts STRUCTURAL parity (one scoring engine, one decision
    function, one VAD) rather than replaying audio, so it stays fast and needs
    no dataset or running server. The numeric end-to-end parity above was
    verified live and is recorded in DECISION.md D7.10.
"""
from __future__ import annotations

import inspect
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import main as srv                                   # noqa: E402
from backend.config import Config                                 # noqa: E402

PASSED, FAILED, SKIPPED = [], [], []
CFG = Config()


class Skip(Exception):
    """Raised to mean 'cannot run here', not 'ran and found a defect'. Kept
    distinct from AssertionError so check() can report it without counting it
    against the suite — a missing licensed fixture is an environment fact, not
    a regression."""

# The file-analysis body, as source, is what we assert against. Reading the
# source is deliberate: these are "did someone reintroduce a second code path"
# questions, and only the source can answer them without a live server.
_FILE_FN = None
for _name in ("analyze_audio_file_sync", "_analyze_file_sync", "analyze_file_sync"):
    if hasattr(srv, _name):
        _FILE_FN = getattr(srv, _name)
        break
_FILE_SRC = inspect.getsource(_FILE_FN) if _FILE_FN else ""
_WS_SRC = inspect.getsource(srv.process_chunk_sync)


def check(name, fn):
    try:
        fn()
        PASSED.append(name)
        print(f"  PASS  {name}")
    except Skip as exc:
        SKIPPED.append((name, str(exc)))
        print(f"  SKIP  {name}\n        {exc}")
    except AssertionError as exc:
        FAILED.append((name, str(exc)))
        print(f"  FAIL  {name}\n        {exc}")


def test_file_analysis_function_was_found():
    """Every other test here reads this function's source; if the name drifts,
    they would all vacuously pass."""
    assert _FILE_FN is not None, (
        "could not locate the file-analysis function in backend.main — update "
        "the candidate names in this test, or the parity checks below are "
        "silently testing nothing"
    )


def test_file_path_scores_through_fusion():
    """CAUSE 1. The file path must consult the fusion engine, not state.model
    alone. Otherwise the product answers with a different model than the one
    /health advertises."""
    assert "state.fusion" in _FILE_SRC, (
        "the file-analysis path never references state.fusion — it is scoring "
        "with a single model while the live path scores fused"
    )
    assert "fusion.score(" in _FILE_SRC, (
        "state.fusion is referenced but never scored through; the fused score "
        "must replace the single-model score"
    )


def test_both_paths_use_the_same_decision_function():
    """CAUSES 2+3. One classifier, one ladder, one hysteresis rule. Two
    classifiers is how the thresholds and the distribution drifted apart."""
    assert "classify_call_verdict" in _FILE_SRC, (
        "the file path does not use classify_call_verdict; it is deciding by "
        "some other rule than the live path"
    )
    assert "classify_call_verdict" in _WS_SRC, (
        "the live path no longer uses classify_call_verdict — parity is now "
        "being asserted against the wrong reference"
    )


def test_both_paths_gate_on_the_same_vad():
    """CAUSE 4. The call mean averages speech chunks only, so an ungated path
    computes a different mean over the same audio."""
    assert "speech_probability" in _FILE_SRC, (
        "the file path does not gate on VAD; silence will enter the call mean"
    )
    assert "speech_probability" in _WS_SRC, (
        "the live path no longer uses the shared speech_probability helper"
    )
    assert callable(getattr(srv, "speech_probability", None)), (
        "speech_probability must exist as a shared module-level helper, not be "
        "reimplemented inside each path"
    )


def test_vad_runs_on_raw_audio_in_both_paths():
    """preprocess_chunk rms-normalizes, which lifts a noise floor to target_rms
    and makes the VAD call silence 'speech'. Gating after preprocessing is a
    silent accuracy loss, not a crash."""
    assert "raw_chunks[i]" in _FILE_SRC, (
        "the file path must gate on the RAW chunk (raw_chunks[i]), not the "
        "preprocessed one — rms normalization defeats the VAD"
    )


def test_longest_threat_run_not_trailing_run():
    """CAUSE 3 directly. `max(...)` must appear in the run accumulation, and
    the counter must not simply be whatever survived to the final chunk."""
    assert "final_consecutive = max(" in _FILE_SRC, (
        "the consecutive-threat counter does not track the LONGEST run; a "
        "single quiet chunk at the end will erase all evidence before it"
    )


def test_file_path_reports_which_engine_scored_it():
    """The original bug hid because nothing in the response said which model
    produced the number. An answer that cannot say what produced it cannot be
    checked."""
    assert "scoring_mode" in _FILE_SRC, (
        "the file response does not report scoring_mode; a fusion bypass would "
        "again be invisible to the client"
    )
    assert "call_evidence" in _FILE_SRC, (
        "the file response does not report call_evidence, so its verdict "
        "cannot be compared against the WebSocket's"
    )


def test_evidence_guard_applies_to_files_too():
    """A file IS a call. The minimum-evidence hold that protects live callers
    must not be silently skipped just because the audio arrived as an upload."""
    assert "CALL_MIN_SPEECH_CHUNKS" in _FILE_SRC, (
        "the file path does not honour CALL_MIN_SPEECH_CHUNKS; a 3 s upload "
        "would receive a confident verdict a 3 s call would be denied"
    )


def test_presets_are_long_enough_to_clear_the_evidence_guard():
    """THE DEMO BUG. Presets shorter than the guard can only ever display
    GENUINE — including blatant spoofs — because the verdict never commits.
    At 500 ms per chunk, clearing the guard needs CALL_MIN_SPEECH_CHUNKS/2
    seconds of SPEECH, and real clips are not 100% speech.

    backend/presets/ is ASVspoof-derived and deliberately excluded from the
    public repo (redistribution terms unchecked) — same reasoning the project
    already applies to demo_recordings/ in behaviour_baseline.py. This suite
    is documented elsewhere as "dataset-free by design ... so CI runs every
    one without ASVspoof present"; a hard assert on these files being present
    would make that claim false. SKIP, not FAIL, when they are absent — an
    unwritable-history-book fact about the checkout, not a defect in it."""
    import soundfile as sf   # stdlib `wave` cannot read float32 WAV (format 3)

    preset_dir = Path(__file__).resolve().parent.parent / "backend" / "presets"
    wavs = sorted(preset_dir.glob("*.wav"))
    if not wavs:
        raise Skip(f"no preset wavs in {preset_dir} — excluded from the public "
                    f"repo, not fetched in this checkout")

    need_speech_sec = CFG.CALL_MIN_SPEECH_CHUNKS * (CFG.CHUNK_DURATION_MS / 1000.0)
    for w in wavs:
        info = sf.info(str(w))
        dur = info.frames / info.samplerate
        # 2x headroom: VAD gates pauses, and the measured speech fraction on
        # these clips runs 60-100%.
        assert dur >= need_speech_sec * 2, (
            f"{w.name} is {dur:.1f}s; the evidence guard needs ~{need_speech_sec:.0f}s "
            f"of SPEECH ({CFG.CALL_MIN_SPEECH_CHUNKS} chunks), so this preset can "
            f"never commit a verdict and will always display GENUINE"
        )


# ─── D8.6 — what the audit trail stores, and the wire contract ────────
#
# Everything above asserts the two paths DECIDE alike. Nothing asserted that
# they REPORT alike, or that what is stored matches what was decided. Three
# Sarvam fixtures sent INSUFFICIENT_EVIDENCE on both paths and then persisted
# GENUINE from the live one, and this suite passed the whole time.

def test_insufficient_evidence_is_recorded_on_the_session():
    """THE BUG. `shown_tier` is what teardown persists. It is initialised to
    ("GENUINE","SECURE") and was assigned only in the ladder BELOW the
    evidence-minimum early return, so a call that never met the minimum stored
    GENUINE — the audit trail recording the opposite of the decision, which is
    D7.19's fail-open one layer down."""
    session = srv.SessionState(session_id="t")
    session.call_speech_chunks = CFG.CALL_MIN_SPEECH_CHUNKS - 1
    verdict, alert = srv.classify_call_verdict(0.90, session, CFG)
    assert verdict == "INSUFFICIENT_EVIDENCE", verdict
    assert session.shown_tier[0] == "INSUFFICIENT_EVIDENCE", (
        f"the wire said INSUFFICIENT_EVIDENCE but the session recorded "
        f"{session.shown_tier[0]} — this is what gets persisted at teardown"
    )
    assert session.shown_tier == (verdict, alert), (
        "the stored tier and the returned tier must be the same object of truth"
    )


def test_ladder_survives_an_off_ladder_shown_tier():
    """INSUFFICIENT_EVIDENCE is not a rung on the escalation ladder, so the
    rank lookup must tolerate it. A bare rank[...] would KeyError the moment
    the first real tier is computed — turning a display bug into a 500."""
    session = srv.SessionState(session_id="t")
    session.call_speech_chunks = CFG.CALL_MIN_SPEECH_CHUNKS - 1
    srv.classify_call_verdict(0.90, session, CFG)
    session.call_speech_chunks = CFG.CALL_MIN_SPEECH_CHUNKS
    try:
        verdict, _ = srv.classify_call_verdict(0.05, session, CFG)
    except KeyError as exc:
        raise AssertionError(
            f"rank lookup raised KeyError({exc}) on an off-ladder shown_tier"
        )
    assert verdict == "GENUINE", (
        f"once evidence arrived the real tier should replace the placeholder, "
        f"got {verdict}"
    )


def test_evidence_minimum_cannot_clobber_a_committed_tier():
    """speech_chunks is monotonic, so the early return must never be re-entered
    after the minimum is met. If it ever were, an EMERGENCY would be silently
    downgraded to INSUFFICIENT_EVIDENCE."""
    session = srv.SessionState(session_id="t")
    session.call_speech_chunks = CFG.CALL_MIN_SPEECH_CHUNKS
    for _ in range(CFG.CALL_ESCALATE_CONSECUTIVE + 1):
        srv.classify_call_verdict(0.95, session, CFG)
    assert session.shown_tier[0] == "EMERGENCY", session.shown_tier
    verdict, _ = srv.classify_call_verdict(0.95, session, CFG)
    assert verdict == "EMERGENCY", f"committed tier was lost: {verdict}"


def test_teardown_persists_what_was_shown():
    """If teardown ever stops reading shown_tier, the test above stops
    protecting anything."""
    ws_src = inspect.getsource(srv.firewall_websocket)
    assert "shown_tier" in ws_src, (
        "the WebSocket teardown no longer persists session.shown_tier — "
        "whatever it stores instead is now untested"
    )


def _evidence_keys(src: str) -> set:
    """The literal keys of the call_evidence dict in a function's source."""
    import re
    i = src.find('"call_evidence"')
    if i < 0:
        return set()
    seg = src[i:]
    depth, end = 0, len(seg)
    for j, ch in enumerate(seg):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = j
                break
    body = seg[:end]
    # only keys at the top level of that dict, i.e. not inside a nested {}
    keys, depth = set(), 0
    for m in re.finditer(r'[{}]|"(\w+)":', body):
        if m.group(0) == "{":
            depth += 1
        elif m.group(0) == "}":
            depth -= 1
        elif depth == 1 and m.group(1):
            keys.add(m.group(1))
    return keys


def test_both_paths_report_the_same_call_evidence_keys():
    """D7.10 parity is about the CONTRACT, not only the verdict. The live path
    reported provisional_score / peak_score / strong_chunks / strong_fraction
    and the file path did not; the file path reported longest_threat_run and
    the live path did not. Five keys where a client got a number from one path
    and `undefined` from the other — which is exactly how the console ended up
    hardcoding zeros for uploads and rendering a blank meter under a correct
    verdict."""
    live = _evidence_keys(_WS_SRC)
    filek = _evidence_keys(_FILE_SRC)
    assert live, "could not parse call_evidence from the live path"
    assert filek, "could not parse call_evidence from the file path"
    live_only, file_only = live - filek, filek - live
    assert not live_only and not file_only, (
        f"call_evidence contract differs — live-only: {sorted(live_only)}, "
        f"file-only: {sorted(file_only)}"
    )



if __name__ == "__main__":
    print("D7.10 — serving-path parity (WebSocket vs file upload)")
    for fn in (
        test_file_analysis_function_was_found,
        test_file_path_scores_through_fusion,
        test_both_paths_use_the_same_decision_function,
        test_both_paths_gate_on_the_same_vad,
        test_vad_runs_on_raw_audio_in_both_paths,
        test_longest_threat_run_not_trailing_run,
        test_file_path_reports_which_engine_scored_it,
        test_evidence_guard_applies_to_files_too,
        test_presets_are_long_enough_to_clear_the_evidence_guard,
        test_insufficient_evidence_is_recorded_on_the_session,
        test_ladder_survives_an_off_ladder_shown_tier,
        test_evidence_minimum_cannot_clobber_a_committed_tier,
        test_teardown_persists_what_was_shown,
        test_both_paths_report_the_same_call_evidence_keys,
    ):
        check(fn.__name__.replace("test_", ""), fn)

    total = len(PASSED) + len(FAILED) + len(SKIPPED)
    tail = f", {len(SKIPPED)} skipped" if SKIPPED else ""
    print(f"\n{len(PASSED)}/{total} passed{tail}")
    raise SystemExit(1 if FAILED else 0)
