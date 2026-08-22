"""
D7.3 exit test — locks the one-class objective.

    venv/bin/python tests/test_oc_softmax.py     # no pytest, no dataset needed

WHY THIS EXISTS.
    ASVspoof 2019 LA trains on 6 attacks and evaluates on 13 entirely
    different ones. Binary cross-entropy asks the model to separate two
    classes, which assumes the training spoof class represents the test spoof
    class. It does not:

        d41  baseline                                  31.36% eval EER
        d42  + channel coloration (removes shortcut)    24.90%  <- best
        d51  + feature information (adds capability)    26.80%
        d62  + 16 kHz, 2.4x params (adds capability)    29.93%

    d62 hit the best dev EER ever measured here (1.92%) while scoring WORSE
    THAN CHANCE on four unseen attacks — a BCE head learns one boundary, and
    nothing stops an unseen attack landing confidently on the bonafide side.
    The one-class head learns a CENTRE instead, with a deliberate unclaimed
    region between the margins so that rejection is the default.

THE TWO SILENT FAILURES THESE TESTS EXIST TO CATCH.
    1. Feeding the loss the REMAPPED score (1-cos)/2 instead of raw cos. The
       loss still descends, nothing errors, and the model quietly optimises
       halved margins at half the scale.
    2. Breaking state_dict compatibility. Every existing checkpoint (d41, d42,
       d51, d62) must still load under the default config with strict=True;
       a renamed head key would fail those loads far from this change.
"""
from __future__ import annotations

import os
import sys
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config import Config                       # noqa: E402
from backend.losses import OCSoftmaxLoss                # noqa: E402
from backend.model import DetectSynthNet, OCAngularLayer  # noqa: E402
from backend.train import _forward_for_loss             # noqa: E402

PASSED, FAILED = [], []
CFG = Config()
OC = replace(CFG, LCNN_USE_OC_SOFTMAX=True)


def check(name, fn):
    try:
        fn()
        PASSED.append(name)
        print(f"  PASS  {name}")
    except AssertionError as exc:
        FAILED.append((name, str(exc)))
        print(f"  FAIL  {name}\n        {exc}")


def _x(batch=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(batch, CFG.FEATURE_CHANNELS, CFG.FEATURE_FREQ_BINS,
                       CFG.FEATURE_TIME_FRAMES, generator=g)


def test_default_is_off():
    """Opt-in like every lever here; a silent objective switch would change
    what every future checkpoint means."""
    assert CFG.LCNN_USE_OC_SOFTMAX is False, "LCNN_USE_OC_SOFTMAX must default to False"
    m = DetectSynthNet(CFG).eval()
    assert isinstance(m.classifier[-1], torch.nn.Sigmoid), (
        "default head must still end in Sigmoid"
    )


def test_state_dict_stays_compatible_with_existing_checkpoints():
    """THE REGRESSION THAT WOULD BITE ELSEWHERE. d41/d42/d51/d62 all load with
    strict=True; a changed key or shape breaks them far from this file."""
    baseline = DetectSynthNet(CFG).state_dict()
    rebuilt = DetectSynthNet(CFG)
    missing, unexpected = rebuilt.load_state_dict(baseline, strict=True), None
    assert not missing.missing_keys, f"missing keys: {missing.missing_keys}"
    assert not missing.unexpected_keys, f"unexpected keys: {missing.unexpected_keys}"

    real = Path(__file__).resolve().parent.parent / "weights" / "detect_synth.d42.pth"
    if real.exists():
        sd = torch.load(real, map_location="cpu")
        sd = sd.get("model_state_dict", sd)
        res = DetectSynthNet(CFG).load_state_dict(sd, strict=True)
        assert not res.missing_keys and not res.unexpected_keys, (
            f"d42 no longer loads strictly: missing={res.missing_keys} "
            f"unexpected={res.unexpected_keys}"
        )


def test_oc_head_does_not_add_parameters():
    """Every change that ADDED capability here made unseen-attack EER worse.
    The angular head must drop the bias, not add width."""
    n_bce = DetectSynthNet(CFG).count_parameters()
    n_oc = DetectSynthNet(OC).count_parameters()
    assert n_oc == n_bce - 1, (
        f"OC head has {n_oc} params vs BCE {n_bce}; expected exactly one fewer "
        f"(the dropped bias), not {n_oc - n_bce:+d}"
    )


def test_cosine_is_bounded_and_forward_stays_in_unit_range():
    """forward() must keep the [0,1] serving contract so smoothing, thresholds
    and verdicts are untouched by the objective switch."""
    m = DetectSynthNet(OC).eval()
    with torch.no_grad():
        cos = m.forward_cos(_x(8, 1))
        score = m(_x(8, 1))
    assert cos.shape == (8, 1), f"cos shape {tuple(cos.shape)} != (8, 1)"
    assert float(cos.min()) >= -1.0 - 1e-5 and float(cos.max()) <= 1.0 + 1e-5, (
        f"cos out of [-1,1]: [{float(cos.min()):.4f}, {float(cos.max()):.4f}]"
    )
    assert float(score.min()) >= 0.0 and float(score.max()) <= 1.0, (
        f"forward() out of [0,1]: [{float(score.min()):.4f}, {float(score.max()):.4f}]"
    )
    assert torch.allclose(score, (1.0 - cos) * 0.5, atol=1e-6), (
        "forward() is not the documented monotone remap of forward_cos()"
    )


def test_score_mapping_is_order_reversing_so_eer_is_preserved():
    """(1-cos)/2 must be strictly decreasing in cos. If it were not monotone,
    the reported EER would not correspond to the trained objective at all."""
    cos = torch.linspace(-1, 1, 101)
    score = (1.0 - cos) * 0.5
    assert torch.all(score[1:] < score[:-1]), "mapping is not strictly decreasing"
    assert abs(float(score[0]) - 1.0) < 1e-6 and abs(float(score[-1])) < 1e-6, (
        "mapping does not span [0,1] at the cosine extremes"
    )


def test_forward_for_loss_feeds_raw_cosine_not_the_remapped_score():
    """SILENT FAILURE #1. Handing the loss (1-cos)/2 halves the scale and moves
    both margins; nothing errors and the loss still descends."""
    m = DetectSynthNet(OC).eval()
    x = _x(6, 2)
    with torch.no_grad():
        loss_input, score = _forward_for_loss(m, x)
        cos = m.forward_cos(x)
    assert torch.allclose(loss_input, cos, atol=1e-6), (
        "the loss is NOT being given the raw cosine"
    )
    assert torch.allclose(score, (1.0 - cos) * 0.5, atol=1e-6), (
        "the EER score is not the remapped cosine"
    )

    # Under BCE the two must remain the identical tensor (bit-identical path).
    mb = DetectSynthNet(CFG).eval()
    with torch.no_grad():
        li, sc = _forward_for_loss(mb, x)
    assert torch.equal(li, sc), "under BCE, loss input and score must be the same tensor"


def test_forward_cos_refuses_on_a_sigmoid_model():
    """A probability is not an angle; returning one silently would train the
    one-class loss on garbage."""
    m = DetectSynthNet(CFG).eval()
    try:
        m.forward_cos(_x(2, 3))
    except RuntimeError:
        return
    raise AssertionError("forward_cos() succeeded on a sigmoid-head model")


def test_loss_pulls_bonafide_in_and_pushes_spoof_out():
    """THE MECHANISM. Loss must fall as bonafide cos rises, and fall as spoof
    cos drops. A sign error here trains an inverted detector — the exact
    'worse than chance' signature this objective exists to prevent."""
    loss = OCSoftmaxLoss(0.9, 0.2, 20.0)
    bona = torch.zeros(1)
    spoof = torch.ones(1)

    near = float(loss(torch.tensor([[0.95]]), bona))
    far = float(loss(torch.tensor([[0.10]]), bona))
    assert near < far, f"bonafide: cos=0.95 loss {near:.4f} not < cos=0.10 loss {far:.4f}"

    out = float(loss(torch.tensor([[0.05]]), spoof))
    inside = float(loss(torch.tensor([[0.95]]), spoof))
    assert out < inside, f"spoof: cos=0.05 loss {out:.4f} not < cos=0.95 loss {inside:.4f}"


def test_loss_is_finite_at_the_extremes():
    """SILENT FAILURE. alpha=20 drives the argument to ~+/-20 routinely; the
    naive log(1+exp(.)) form overflows to inf and kills the run mid-epoch."""
    loss = OCSoftmaxLoss(0.9, 0.2, 20.0)
    for cos_val in (-1.0, -0.999, 0.0, 0.999, 1.0):
        for lbl in (0.0, 1.0):
            v = loss(torch.tensor([[cos_val]]), torch.tensor([lbl]))
            assert torch.isfinite(v), f"loss is {v} at cos={cos_val}, label={lbl}"
            assert float(v) >= 0.0, f"negative loss {float(v)} at cos={cos_val}"


def test_loss_rejects_overlapping_margins():
    """m_spoof >= m_bonafide collapses the unclaimed region that makes
    rejection the default — the entire reason for the asymmetry."""
    for bad in ((0.2, 0.9), (0.5, 0.5)):
        try:
            OCSoftmaxLoss(margin_bonafide=bad[0], margin_spoof=bad[1])
        except ValueError:
            continue
        raise AssertionError(f"accepted overlapping margins {bad}")


def test_gradients_reach_the_centre_and_the_trunk():
    """The learnable centre must actually train, and gradient must flow back
    through the whole network — a detached head would train nothing."""
    m = DetectSynthNet(OC).train()
    loss_fn = OCSoftmaxLoss(0.9, 0.2, 20.0)
    x = _x(8, 4)
    labels = torch.tensor([0., 1., 0., 1., 0., 1., 0., 1.]).unsqueeze(1)
    loss_input, _ = _forward_for_loss(m, x)
    loss_fn(loss_input, labels).backward()

    head = [mod for mod in m.classifier if isinstance(mod, OCAngularLayer)][0]
    assert head.weight.grad is not None, "no gradient reached the one-class centre"
    assert float(head.weight.grad.abs().sum()) > 0, "centre gradient is all zero"

    first_conv = next(p for p in m.features.parameters() if p.requires_grad)
    assert first_conv.grad is not None and float(first_conv.grad.abs().sum()) > 0, (
        "no gradient reached the conv trunk"
    )


def test_objective_excluded_from_feature_fingerprint():
    """The objective changes what the model learns, not how features are built
    (D5.4). Including it would spuriously invalidate every checkpoint."""
    for field, value in (
        ("LCNN_USE_OC_SOFTMAX", True),
        ("OC_MARGIN_BONAFIDE", 0.8),
        ("OC_MARGIN_SPOOF", 0.3),
        ("OC_ALPHA", 10.0),
    ):
        assert CFG.feature_fingerprint() == replace(
            CFG, **{field: value}
        ).feature_fingerprint(), f"{field} must not change the feature fingerprint"


if __name__ == "__main__":
    print("D7.3 — one-class (OC-Softmax) objective")
    for fn in (
        test_default_is_off,
        test_state_dict_stays_compatible_with_existing_checkpoints,
        test_oc_head_does_not_add_parameters,
        test_cosine_is_bounded_and_forward_stays_in_unit_range,
        test_score_mapping_is_order_reversing_so_eer_is_preserved,
        test_forward_for_loss_feeds_raw_cosine_not_the_remapped_score,
        test_forward_cos_refuses_on_a_sigmoid_model,
        test_loss_pulls_bonafide_in_and_pushes_spoof_out,
        test_loss_is_finite_at_the_extremes,
        test_loss_rejects_overlapping_margins,
        test_gradients_reach_the_centre_and_the_trunk,
        test_objective_excluded_from_feature_fingerprint,
    ):
        check(fn.__name__.replace("test_", ""), fn)

    print(f"\n{len(PASSED)}/{len(PASSED) + len(FAILED)} passed")
    raise SystemExit(1 if FAILED else 0)
