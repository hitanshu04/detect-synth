"""
D7.9 exit test — locks the call-level decision layer.

    venv/bin/python tests/test_call_evidence.py    # no pytest, no dataset

THE BUG THIS FIXED, MEASURED END-TO-END.
    Every accuracy number in this project aggregates a whole utterance by MEAN.
    The product did not: it drove the verdict from a median-of-3 chunk window,
    which reacts to instantaneous spikes. Driving 60-chunk calls through the
    real WebSocket:

        genuine caller   call-mean 0.113-0.169   but SPIKES to 0.774
        verdict shown    SUSPICIOUS / SYNTHETIC / EMERGENCY

    Real humans were being accused while their call mean sat far below any
    threat threshold. Evaluation and product were measuring different things,
    and only evaluation had ever been checked.

    After the fix, on the same calls: 0/3 genuine callers flagged,
    11/13 deepfake families flagged.

WHY THE CONSTANTS ARE WHAT THEY ARE — all measured on the SERVING path, not
on eval score files. That distinction cost two debugging cycles:

    thresholds from eval UTTERANCE scores  -> SUSPICIOUS 0.174
    measured MAX genuine call-mean          -> 0.174
    => a real caller sat exactly on the line and flagged.

    worst running genuine call-mean, by evidence accumulated:
        10 chunks  0.234      20 chunks  0.174      30 chunks  0.170
    => committing at 10 flagged a caller whose FINAL mean was a safe 0.169.

    Shipped: 30 chunks (~15 s of speech), SUSPICIOUS at 0.187.
"""
from __future__ import annotations

import os
import sys
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config import Config                                  # noqa: E402
from backend.main import SessionState, classify_call_verdict       # noqa: E402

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


def _session(chunks: int = 0, total: float = 0.0) -> SessionState:
    s = SessionState(session_id="t")
    s.call_speech_chunks = chunks
    s.call_score_sum = total
    return s


def _drive(session, mean, n, config=CFG):
    """Feed the same call-mean n times; return the last verdict."""
    out = None
    for _ in range(n):
        out = classify_call_verdict(mean, session, config)
    return out


def test_enabled_by_default():
    """Unlike every other lever here this defaults ON, because it is a FIX:
    the spike-driven ladder demonstrably accused real humans."""
    assert CFG.CALL_MEAN_ENABLED is True, "the call-level decision layer must be on"


def test_holds_genuine_until_minimum_evidence():
    """THE CORE GUARD, both halves.

    Below the minimum the running mean is noisy and biased by whichever chunks
    arrive first — measured worst case 0.234 at 10 chunks — so no accusation
    may be made: a false EMERGENCY in the first seconds is unrecoverable.

    But the held state must NOT be GENUINE either (D7.19). It used to be, and
    that turned "I do not know yet" into "this caller is safe": three Sarvam
    deepfakes landing just under the minimum (25/22/16 speech chunks) were
    reported GENUINE while their median chunk score was 0.54-0.62. Missing
    evidence must fail closed."""
    for chunks in (0, 1, 5, CFG.CALL_MIN_SPEECH_CHUNKS - 1):
        s = _session(chunks)
        # A blatantly synthetic mean must STILL be held back...
        v, level = classify_call_verdict(0.99, s, CFG)
        assert v not in ("SUSPICIOUS", "SYNTHETIC", "EMERGENCY"), (
            f"flagged at {chunks} speech chunks (minimum is "
            f"{CFG.CALL_MIN_SPEECH_CHUNKS}); the early mean is not trustworthy"
        )
        # ...and must not be laundered into a clean bill of health.
        assert v == "INSUFFICIENT_EVIDENCE", (
            f"at {chunks} speech chunks the verdict was {v!r}; below the "
            f"evidence minimum the only honest answer is INSUFFICIENT_EVIDENCE"
        )
        assert level == "PENDING", f"alert level {level!r} should be PENDING"


def test_flags_once_evidence_is_sufficient():
    """The hold must not become a permanent mute."""
    s = _session(CFG.CALL_MIN_SPEECH_CHUNKS)
    v, level = _drive(s, 0.99, CFG.CALL_ESCALATE_CONSECUTIVE)
    assert v == "EMERGENCY", f"a 0.99 call-mean produced {v}, expected EMERGENCY"
    assert level == "CRITICAL", f"alert level {level!r} does not match EMERGENCY"


def test_genuine_callers_never_flag_at_the_measured_maximum():
    """THE HARD UX REQUIREMENT. The worst genuine call-mean measured over 20
    real calls through the live WebSocket is 0.174. It must sit safely below
    SUSPICIOUS, with margin — a real human shown as suspicious is a demo
    failure regardless of what the EER says."""
    worst_measured_genuine = 0.174
    assert CFG.CALL_SUSPICIOUS_THRESHOLD > worst_measured_genuine, (
        f"SUSPICIOUS={CFG.CALL_SUSPICIOUS_THRESHOLD} is not above the worst "
        f"measured genuine call-mean ({worst_measured_genuine}). A real caller "
        f"would flag."
    )
    s = _session(CFG.CALL_MIN_SPEECH_CHUNKS)
    v, _ = _drive(s, worst_measured_genuine, 20)
    assert v == "GENUINE", f"the worst measured genuine call scored {v}"


def test_ladder_is_monotonic():
    """A lower tier firing above a higher one makes the ordering incoherent."""
    assert (CFG.CALL_SUSPICIOUS_THRESHOLD
            < CFG.CALL_SYNTHETIC_THRESHOLD
            < CFG.CALL_EMERGENCY_THRESHOLD), (
        f"non-monotonic ladder: {CFG.CALL_SUSPICIOUS_THRESHOLD}, "
        f"{CFG.CALL_SYNTHETIC_THRESHOLD}, {CFG.CALL_EMERGENCY_THRESHOLD}"
    )


def test_each_tier_is_reachable():
    """A tier that can never fire is dead config pretending to be a policy."""
    for mean, expect in (
        (CFG.CALL_SUSPICIOUS_THRESHOLD + 1e-6, "SUSPICIOUS"),
        (CFG.CALL_SYNTHETIC_THRESHOLD + 1e-6, "SYNTHETIC"),
        (CFG.CALL_EMERGENCY_THRESHOLD + 1e-6, "EMERGENCY"),
        (CFG.CALL_SUSPICIOUS_THRESHOLD - 1e-6, "GENUINE"),
    ):
        s = _session(CFG.CALL_MIN_SPEECH_CHUNKS)
        v, _ = _drive(s, mean, CFG.CALL_ESCALATE_CONSECUTIVE)
        assert v == expect, f"call-mean {mean:.6f} gave {v}, expected {expect}"


def test_escalation_requires_sustained_evidence():
    """SILENT UX FAILURE. Without hysteresis a running mean that wanders across
    a threshold makes the UI flash an accusation at a real caller and then take
    it back — measured on a genuine call whose FINAL mean was a safe 0.169."""
    s = _session(CFG.CALL_MIN_SPEECH_CHUNKS)
    for i in range(CFG.CALL_ESCALATE_CONSECUTIVE - 1):
        v, _ = classify_call_verdict(0.99, s, CFG)
        assert v == "GENUINE", (
            f"escalated after only {i + 1} chunks; "
            f"{CFG.CALL_ESCALATE_CONSECUTIVE} consecutive are required"
        )
    v, _ = classify_call_verdict(0.99, s, CFG)
    assert v == "EMERGENCY", "never escalated even after the hold was satisfied"


def test_a_single_transient_spike_cannot_escalate():
    """The exact failure mode: one high chunk mid-call must not accuse anyone."""
    s = _session(CFG.CALL_MIN_SPEECH_CHUNKS)
    _drive(s, 0.10, 10)                       # settled, clearly genuine
    v, _ = classify_call_verdict(0.99, s, CFG)  # one spike
    assert v == "GENUINE", f"a single spike escalated to {v}"


def test_de_escalation_is_immediate_and_asymmetric():
    """Clearing a caller is never the dangerous direction, and making a real
    human wait to be un-flagged is the worse experience."""
    s = _session(CFG.CALL_MIN_SPEECH_CHUNKS)
    _drive(s, 0.99, CFG.CALL_ESCALATE_CONSECUTIVE)
    assert s.shown_tier[0] == "EMERGENCY", "setup failed to reach EMERGENCY"
    v, _ = classify_call_verdict(0.01, s, CFG)   # ONE low chunk
    assert v == "GENUINE", (
        f"de-escalation took more than one chunk (got {v}); clearing must be "
        f"immediate while escalation is held"
    )


def test_mean_accumulates_only_speech_and_never_grows_unbounded():
    """Pauses must neither dilute the mean nor stall it, and a long call must
    not accumulate an unbounded list — the state is a running sum for a reason."""
    s = _session()
    assert s.call_mean_score() == 0.0, "empty call should score 0.0, not divide by zero"
    for v in (0.2, 0.4, 0.6):
        s.call_score_sum += v
        s.call_speech_chunks += 1
    assert abs(s.call_mean_score() - 0.4) < 1e-9, f"mean is {s.call_mean_score()}"
    assert isinstance(s.call_score_sum, float), "score history must be a running sum"


def test_disabling_falls_back_to_the_legacy_ladder():
    """The old path must remain intact so the change is reversible."""
    off = replace(CFG, CALL_MEAN_ENABLED=False)
    assert off.CALL_MEAN_ENABLED is False
    # The legacy thresholds must still be present and monotonic to fall back to.
    assert (off.SUSPICIOUS_THRESHOLD
            <= off.SYNTHETIC_THRESHOLD
            <= off.EMERGENCY_THRESHOLD), "legacy ladder is no longer coherent"


def test_excluded_from_feature_fingerprint():
    """A decision-layer policy is not a feature-distribution parameter (D5.4)."""
    # NOTE (D7.13): these probe values must keep the ladder ORDERED. Config now
    # rejects a non-monotonic call ladder outright, and the old probe here used
    # SUSPICIOUS=0.5 against SYNTHETIC=0.28 — a ladder in which SUSPICIOUS
    # outranks SYNTHETIC and the tiers are unorderable. The value was arbitrary;
    # what this test actually asserts is that CALL_* fields are excluded from
    # the feature fingerprint, which 0.20 exercises exactly as well.
    for field, value in (
        ("CALL_MEAN_ENABLED", False),
        ("CALL_MIN_SPEECH_CHUNKS", 99),
        ("CALL_SUSPICIOUS_THRESHOLD", 0.20),
        ("CALL_ESCALATE_CONSECUTIVE", 12),
    ):
        assert CFG.feature_fingerprint() == replace(
            CFG, **{field: value}
        ).feature_fingerprint(), f"{field} must not change the feature fingerprint"


# ═══════════════════════════════════════════════════════════════════
# D7.14 — the call statistic must not depend on how long you listened
# ═══════════════════════════════════════════════════════════════════
#
# THE BUG, MEASURED ON THE LIVE MICROPHONE. One Sarvam clip, same phone, same
# distance, same thresholds — only the duration differed:
#
#     24 s of audio -> call mean 0.4203 -> flagged
#     57 s of audio -> call mean 0.2818 -> MISSED
#
# The cumulative mean is unbounded, so it kept absorbing chunks and fell
# monotonically 0.776 -> 0.282 as ordinary later speech averaged away strong
# early evidence. It crossed back under the threshold at chunk 101 and
# de-escalation is immediate, so a correctly-flagged call silently un-flagged
# itself after 50 seconds of listening.
#
# window_max_mean is a bounded window plus a running maximum. The two
# properties below are STRUCTURAL — they hold for any audio, which is why this
# was chosen over p75, a statistic that measured better but only on the one
# genuine session available at the time.

def _feed(scores, config):
    s = SessionState(session_id="t")
    for v in scores:
        s.observe_speech_score(v, config)
    return s


def test_window_statistic_is_the_default():
    """A duration-dependent verdict is a correctness bug, not a preference."""
    assert CFG.CALL_STATISTIC == "window_max_mean", (
        f"CALL_STATISTIC is {CFG.CALL_STATISTIC!r}; the cumulative mean makes "
        f"the verdict a function of call length"
    )


def test_unknown_statistic_is_rejected():
    """Falling back silently would reinstate the bug under a config that
    claims to have fixed it."""
    try:
        replace(CFG, CALL_STATISTIC="p75")
    except ValueError:
        return
    raise AssertionError("an unknown CALL_STATISTIC was accepted")


def test_listening_longer_cannot_lower_the_statistic():
    """THE CORE PROPERTY. Monotone in evidence: more audio may only raise the
    score. This is what makes 'flagged, then silently un-flagged' unreachable."""
    win = replace(CFG, CALL_STATISTIC="window_max_mean")
    strong = [0.8] * win.CALL_WINDOW_CHUNKS
    s = SessionState(session_id="t")
    seen = []
    for v in strong + [0.02] * 60:          # strong opening, then quiet forever
        s.observe_speech_score(v, win)
        seen.append(s.call_mean_score(win))
    for a, b in zip(seen, seen[1:]):
        assert b >= a - 1e-12, (
            f"statistic DECREASED from {a:.4f} to {b:.4f}; a call can now be "
            f"un-flagged simply by continuing to listen"
        )


def test_cumulative_mean_demonstrably_has_the_bug():
    """Pins the behaviour being replaced, so the comparison stays honest and
    the fallback's cost is documented rather than asserted."""
    cum = replace(CFG, CALL_STATISTIC="cumulative_mean")
    strong = [0.8] * cum.CALL_WINDOW_CHUNKS
    early = _feed(strong, cum).call_mean_score(cum)
    late = _feed(strong + [0.02] * 60, cum).call_mean_score(cum)
    assert late < early, "expected the cumulative mean to decay; it did not"
    assert early - late > 0.3, (
        f"cumulative mean fell only {early - late:.3f}; the measured live "
        f"failure was a fall of ~0.49 over 57 s"
    )


def test_same_audio_same_answer_regardless_of_trailing_speech():
    """DURATION INDEPENDENCE, stated as the product requirement: a caller does
    not become genuine by talking for longer."""
    win = replace(CFG, CALL_STATISTIC="window_max_mean")
    strong = [0.8] * win.CALL_WINDOW_CHUNKS
    short = _feed(strong, win).call_mean_score(win)
    long_ = _feed(strong + [0.25] * 120, win).call_mean_score(win)
    assert abs(short - long_) < 1e-9, (
        f"same opening scored {short:.4f} short vs {long_:.4f} long — the "
        f"verdict still depends on how long the call ran"
    )


def test_window_needs_to_be_full_before_it_counts():
    """A partial window is a small sample with a large variance, and the
    evidence guard exists precisely so early noise cannot decide a call."""
    win = replace(CFG, CALL_STATISTIC="window_max_mean")
    s = _feed([0.99] * (win.CALL_WINDOW_CHUNKS - 1), win)
    assert s.call_mean_score(win) == 0.0, (
        "an incomplete window produced a score; a few loud chunks could then "
        "carry a verdict"
    )
    s.observe_speech_score(0.99, win)
    assert s.call_mean_score(win) > 0.9, "a full window failed to register"


def test_both_statistics_agree_when_the_call_is_uniform():
    """Sanity: the two differ only because real calls are non-stationary. On
    constant input they must coincide, or one of them is simply miscomputing."""
    for stat in ("window_max_mean", "cumulative_mean"):
        c = replace(CFG, CALL_STATISTIC=stat)
        v = _feed([0.42] * (c.CALL_WINDOW_CHUNKS * 3), c).call_mean_score(c)
        assert abs(v - 0.42) < 1e-9, f"{stat} gave {v:.6f} on constant 0.42 input"


def test_statistic_excluded_from_feature_fingerprint():
    """A decision-layer statistic is not a feature-distribution parameter (D5.4)."""
    for field, value in (("CALL_STATISTIC", "cumulative_mean"),
                         ("CALL_WINDOW_CHUNKS", 45)):
        assert CFG.feature_fingerprint() == replace(
            CFG, **{field: value}
        ).feature_fingerprint(), f"{field} must not change the feature fingerprint"


if __name__ == "__main__":
    print("D7.9/D7.14 — call-level evidence accumulation")
    for fn in (
        test_enabled_by_default,
        test_holds_genuine_until_minimum_evidence,
        test_flags_once_evidence_is_sufficient,
        test_genuine_callers_never_flag_at_the_measured_maximum,
        test_ladder_is_monotonic,
        test_each_tier_is_reachable,
        test_escalation_requires_sustained_evidence,
        test_a_single_transient_spike_cannot_escalate,
        test_de_escalation_is_immediate_and_asymmetric,
        test_mean_accumulates_only_speech_and_never_grows_unbounded,
        test_disabling_falls_back_to_the_legacy_ladder,
        test_excluded_from_feature_fingerprint,
        # D7.14 — duration independence of the call statistic
        test_window_statistic_is_the_default,
        test_unknown_statistic_is_rejected,
        test_listening_longer_cannot_lower_the_statistic,
        test_cumulative_mean_demonstrably_has_the_bug,
        test_same_audio_same_answer_regardless_of_trailing_speech,
        test_window_needs_to_be_full_before_it_counts,
        test_both_statistics_agree_when_the_call_is_uniform,
        test_statistic_excluded_from_feature_fingerprint,
    ):
        check(fn.__name__.replace("test_", ""), fn)

    print(f"\n{len(PASSED)}/{len(PASSED) + len(FAILED)} passed")
    raise SystemExit(1 if FAILED else 0)
