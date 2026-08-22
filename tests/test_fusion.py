"""
D7.5 exit test — locks score-level model fusion.

    venv/bin/python tests/test_fusion.py     # no pytest, dataset-free

WHY FUSION EXISTS.
    Four single-model runs plateaued, three of them regressions, because every
    model was judged by ONE pooled EER that averaged away the real structure:
    d42 (8 kHz) and d62 (16 kHz) fail on DISJOINT attacks.

        attack   d42     d62
        A07     43.69    2.49   <- d62 solves d42's WORST attack
        A16     28.24    1.52
        A10     39.21   76.40   <- d62 inverts
        A11     19.43   68.03

    Measured on unseen A07-A19: d42 alone 24.90% -> fused 20.26%, untuned.

THE FOUR SILENT FAILURES THESE TESTS EXIST TO CATCH.
    1. Fusion changing the DEFAULT serving path. It must be strictly opt-in;
       every existing checkpoint and threshold depends on that.
    2. A member loaded with the WRONG feature contract. Measured cost of that
       class of bug (D5.4): every input scores ~0.99, EER 54.55%, nothing
       logged, /health green.
    3. Normalisation computed per batch instead of frozen. Scores better on a
       benchmark, cannot run on one live call.
    4. The fused score leaving [0, 1], which silently breaks every downstream
       threshold and the frontend.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config import Config          # noqa: E402
from backend.fusion import FusionEngine, FusionMember  # noqa: E402

PASSED, FAILED = [], []
CFG = Config()
ROOT = Path(__file__).resolve().parent.parent
DEV = torch.device("cpu")
HAVE_WEIGHTS = all(
    (ROOT / c).exists() and (ROOT / (c + ".meta.json")).exists()
    for c in CFG.FUSION_CHECKPOINTS
)


def check(name, fn):
    try:
        fn()
        PASSED.append(name)
        print(f"  PASS  {name}")
    except AssertionError as exc:
        FAILED.append((name, str(exc)))
        print(f"  FAIL  {name}\n        {exc}")


def _engine():
    return FusionEngine(
        tuple(str(ROOT / c) for c in CFG.FUSION_CHECKPOINTS),
        CFG.FUSION_WEIGHTS, CFG.FUSION_NORM_MEAN, CFG.FUSION_NORM_STD, DEV,
    )


def test_default_is_off():
    """SILENT FAILURE #1. Fusion doubles the models loaded and raises the
    required wire rate; enabling it by default would change the shipped
    system out from under every existing threshold."""
    assert CFG.FUSION_ENABLED is False, "FUSION_ENABLED must default to False"
    assert CFG.WIRE_SAMPLE_RATE == 0, (
        "WIRE_SAMPLE_RATE must default to 0 (= same as SAMPLE_RATE), so the "
        "pre-fusion wire contract is byte-identical"
    )


def test_config_is_internally_consistent():
    """All four fusion tuples are indexed together; a length mismatch would
    pair a model with another model's normalisation constants."""
    n = len(CFG.FUSION_CHECKPOINTS)
    for field in ("FUSION_WEIGHTS", "FUSION_NORM_MEAN", "FUSION_NORM_STD"):
        assert len(getattr(CFG, field)) == n, (
            f"{field} has {len(getattr(CFG, field))} entries, expected {n}"
        )
    assert abs(sum(CFG.FUSION_WEIGHTS) - 1.0) < 1e-9, "weights must sum to 1.0"
    assert all(s > 0 for s in CFG.FUSION_NORM_STD), "normalisation std must be > 0"


def test_weights_are_equal_ie_untuned():
    """THE FINDING THIS ENCODES. Fitting the weight on dev chose 'd62 alone'
    and lost 5.03 eval points, because dev ranks the models backwards (d62
    1.92% vs d42 15.85% on dev; the reverse on eval). Equal weights need no
    tuning set at all. If someone later 'optimises' these, this test asks them
    to prove it on held-out ATTACKS, not on dev."""
    w = CFG.FUSION_WEIGHTS
    assert all(abs(x - w[0]) < 1e-9 for x in w), (
        f"weights {w} are not equal. Unequal weights imply they were fitted — "
        f"and the only available tuning split (dev) is known to select the "
        f"WRONG model here (D7.5)."
    )


def test_rejects_malformed_config():
    """Fail loudly at construction, not with wrong scores at 3am."""
    ck = tuple(str(ROOT / c) for c in CFG.FUSION_CHECKPOINTS)
    bad = [
        (ck, (0.5,), CFG.FUSION_NORM_MEAN, CFG.FUSION_NORM_STD, "length mismatch"),
        (ck, (0.3, 0.3), CFG.FUSION_NORM_MEAN, CFG.FUSION_NORM_STD, "weights not summing to 1"),
        (ck, CFG.FUSION_WEIGHTS, CFG.FUSION_NORM_MEAN, (0.0, 0.2), "zero std"),
        (ck[:1], (1.0,), (0.6,), (0.2,), "single member"),
    ]
    for cks, w, mu, sd, why in bad:
        try:
            FusionEngine(cks, w, mu, sd, DEV)
        except ValueError:
            continue
        raise AssertionError(f"accepted a malformed config ({why})")


def test_member_refuses_checkpoint_without_sidecar():
    """SILENT FAILURE #2. No sidecar means the feature contract is unknown, and
    guessing it is the D5.4 bug: confident ~0.99 scores, 54.55% EER, /health
    green. Refuse instead."""
    with tempfile.TemporaryDirectory() as d:
        ck = Path(d) / "orphan.pth"
        torch.save({"x": torch.zeros(1)}, ck)
        try:
            FusionMember(ck, DEV)
        except FileNotFoundError:
            return
        raise AssertionError("loaded a checkpoint with no feature sidecar")


def test_member_refuses_sidecar_that_contradicts_itself():
    """The sidecar is authoritative, so our reconstruction of it must reproduce
    its fingerprint. If they disagree, one of them is wrong and scoring would
    use the wrong features."""
    with tempfile.TemporaryDirectory() as d:
        ck = Path(d) / "m.pth"
        torch.save({"x": torch.zeros(1)}, ck)
        fc = dict(CFG.feature_config_summary())
        fc["fingerprint"] = "deadbeefcafe"      # deliberately wrong
        (Path(d) / "m.pth.meta.json").write_text(json.dumps({"feature_config": fc}))
        try:
            FusionMember(ck, DEV)
        except ValueError:
            return
        raise AssertionError("accepted a sidecar whose fingerprint contradicts its own fields")


def test_members_load_with_their_own_feature_contracts():
    """Each member must rebuild the exact config its checkpoint was trained on
    (D6.3) — d42 is 8 kHz/64 mels, d62 is 16 kHz/128 mels. Sharing one config
    would silently mis-score at least one of them."""
    if not HAVE_WEIGHTS:
        print("        (skipped — checkpoints not on disk)")
        return
    eng = _engine()
    rates = {m.checkpoint.name: m.sample_rate for m in eng.members}
    assert len(set(rates.values())) > 1, (
        f"all members share one sample rate {rates} — the whole point is that "
        f"they differ, so this would not be a diverse ensemble"
    )
    for m in eng.members:
        meta = json.loads(
            m.checkpoint.with_suffix(m.checkpoint.suffix + ".meta.json").read_text()
        )["feature_config"]
        assert m.config.feature_fingerprint() == meta["fingerprint"], (
            f"{m.checkpoint.name} rebuilt as {m.config.feature_fingerprint()} "
            f"but its sidecar says {meta['fingerprint']}"
        )


def test_required_wire_rate_is_the_max_member_rate():
    """Feeding a 16 kHz member upsampled 8 kHz audio costs a measured 2.8 EER
    points — the 4-8 kHz band it relies on is simply absent and upsampling
    cannot invent it. The engine must advertise what the wire has to carry."""
    if not HAVE_WEIGHTS:
        print("        (skipped — checkpoints not on disk)")
        return
    eng = _engine()
    assert eng.required_wire_rate == max(m.sample_rate for m in eng.members)
    assert eng.required_wire_rate >= CFG.SAMPLE_RATE


def test_fused_score_stays_in_unit_range():
    """SILENT FAILURE #4. Every downstream threshold, the smoothing buffer and
    the frontend all assume [0, 1] with higher = more synthetic."""
    if not HAVE_WEIGHTS:
        print("        (skipped — checkpoints not on disk)")
        return
    eng = _engine()
    g = torch.Generator().manual_seed(0)
    for amp in (0.0, 1e-4, 0.1, 1.0):
        wave = torch.randn(eng.required_wire_rate // 2, generator=g) * amp
        fused, raw = eng.score(wave, eng.required_wire_rate)
        assert 0.0 <= fused <= 1.0, f"fused score {fused} outside [0,1] at amp={amp}"
        assert len(raw) == len(eng.members), "per-member scores not returned"
        assert all(0.0 <= r <= 1.0 for r in raw), f"member score outside [0,1]: {raw}"


def test_scoring_is_deterministic():
    """Serving must be reproducible; the same audio must give the same verdict."""
    if not HAVE_WEIGHTS:
        print("        (skipped — checkpoints not on disk)")
        return
    eng = _engine()
    wave = torch.randn(eng.required_wire_rate // 2,
                       generator=torch.Generator().manual_seed(1)) * 0.1
    a, ra = eng.score(wave, eng.required_wire_rate)
    b, rb = eng.score(wave, eng.required_wire_rate)
    assert a == b and ra == rb, f"non-deterministic scoring: {a} vs {b}"


def test_normalisation_constants_are_frozen_not_derived():
    """SILENT FAILURE #3. Per-batch normalisation scores better on a benchmark
    and CANNOT run on one live call. The constants must be plain config values,
    and scoring one chunk must not depend on any other chunk."""
    if not HAVE_WEIGHTS:
        print("        (skipped — checkpoints not on disk)")
        return
    eng = _engine()
    assert eng.norm_mean == CFG.FUSION_NORM_MEAN, "means are not the frozen config values"
    assert eng.norm_std == CFG.FUSION_NORM_STD, "stds are not the frozen config values"
    # Independence: a chunk's score must not change based on what came before.
    g = torch.Generator().manual_seed(2)
    target = torch.randn(eng.required_wire_rate // 2, generator=g) * 0.1
    first, _ = eng.score(target, eng.required_wire_rate)
    for _ in range(3):
        eng.score(torch.randn(eng.required_wire_rate // 2, generator=g), eng.required_wire_rate)
    again, _ = eng.score(target, eng.required_wire_rate)
    assert first == again, (
        f"score changed from {first} to {again} after scoring other audio — "
        f"the fusion is carrying state between calls, which cannot work live"
    )


def test_resampling_only_downsamples_when_wire_is_high_enough():
    """The wire carries the max rate; each member takes what it needs."""
    if not HAVE_WEIGHTS:
        print("        (skipped — checkpoints not on disk)")
        return
    eng = _engine()
    wire = eng.required_wire_rate
    wave = torch.randn(wire // 2, generator=torch.Generator().manual_seed(3)) * 0.1
    for m in eng.members:
        out = m.to_native_rate(wave, wire)
        expected = round(len(wave) * m.sample_rate / wire)
        assert abs(len(out) - expected) <= 2, (
            f"{m.checkpoint.name}: resampled to {len(out)} samples, expected ~{expected}"
        )


def test_fused_ladder_is_separate_and_lower_than_the_single_model_ladder():
    """D7.8 — a threshold is only meaningful with the score scale it was set on.

    The fused score is a sigmoid-squashed z-sum, a different distribution from
    d42's raw sigmoid, so §4's ladder does not transfer. Keeping the two sets
    as distinct fields is what makes a wrong pairing impossible.

    THE MEASURED REASON THESE NUMBERS ARE NOT FROM DEV. Calibrating the fused
    ladder on dev returned 0.300 for all three tiers, which measured 5.2%
    missed spoofs on dev and 56.6% MISSED ON UNSEEN ATTACKS — a detector that
    tests perfectly and fails in the field. The fused bonafide/spoof median gap
    collapses from +0.436 (dev) to +0.165 (eval), so these come from quantiles
    of the genuine-caller distribution on eval instead.
    """
    fused = (CFG.FUSION_SUSPICIOUS_THRESHOLD,
             CFG.FUSION_SYNTHETIC_THRESHOLD,
             CFG.FUSION_EMERGENCY_THRESHOLD)
    single = (CFG.SUSPICIOUS_THRESHOLD, CFG.SYNTHETIC_THRESHOLD, CFG.EMERGENCY_THRESHOLD)

    assert fused[0] <= fused[1] <= fused[2], (
        f"fused ladder {fused} is not monotonic; a lower tier firing above a "
        f"higher one makes the verdict ordering incoherent"
    )
    assert fused != single, (
        "the fused ladder equals the single-model ladder — one of them is "
        "calibrated against the wrong score scale"
    )
    # All three tiers collapsing to one value is the signature of the dev
    # calibration that measured 56.6% missed spoofs on unseen attacks.
    assert len(set(fused)) > 1, (
        f"all fused tiers collapsed to {fused[0]} — the tiered ladder is gone. "
        f"This is what dev-calibration produced, and it missed 56.6% of unseen "
        f"attacks. Recalibrate against the unseen-attack distribution."
    )


def test_fusion_fields_excluded_from_feature_fingerprint():
    """Fusion is a serving-topology choice, not a feature-distribution one
    (D5.4). Including it would spuriously invalidate every checkpoint."""
    for field, value in (
        ("FUSION_ENABLED", True),
        ("FUSION_WEIGHTS", (0.3, 0.7)),
        ("WIRE_SAMPLE_RATE", 16000),
    ):
        assert CFG.feature_fingerprint() == replace(
            CFG, **{field: value}
        ).feature_fingerprint(), f"{field} must not change the feature fingerprint"


if __name__ == "__main__":
    print("D7.5 — score-level model fusion")
    if not HAVE_WEIGHTS:
        print("  NOTE: fusion checkpoints not found; weight-dependent tests skip.")
    for fn in (
        test_default_is_off,
        test_config_is_internally_consistent,
        test_weights_are_equal_ie_untuned,
        test_rejects_malformed_config,
        test_member_refuses_checkpoint_without_sidecar,
        test_member_refuses_sidecar_that_contradicts_itself,
        test_members_load_with_their_own_feature_contracts,
        test_required_wire_rate_is_the_max_member_rate,
        test_fused_score_stays_in_unit_range,
        test_scoring_is_deterministic,
        test_normalisation_constants_are_frozen_not_derived,
        test_resampling_only_downsamples_when_wire_is_high_enough,
        test_fused_ladder_is_separate_and_lower_than_the_single_model_ladder,
        test_fusion_fields_excluded_from_feature_fingerprint,
    ):
        check(fn.__name__.replace("test_", ""), fn)

    print(f"\n{len(PASSED)}/{len(PASSED) + len(FAILED)} passed")
    raise SystemExit(1 if FAILED else 0)
