"""
Phase 2 exit test — proves the LFCC-LCNN model is correct and drop-in.

This locks the contract every caller (main.py, train.py) already depends on,
AND the LCNN-specific invariants that make the architecture what it claims to
be. If any of these break, the model silently stops being a valid replacement.

    venv/bin/python -m pytest tests/test_model_lcnn.py -q
    venv/bin/python tests/test_model_lcnn.py            # no pytest needed

What each test defends (interview-ready reasoning):

  1. forward_shape_and_range   — [B,2,64,32] → [B,1] in [0,1]. The head ends in
     Sigmoid, so train.py's nn.BCELoss (which expects probabilities, not
     logits) is correct. A wrong shape/range would break both training and the
     WebSocket verdict path.
  2. mfm_halves_channels       — Max-Feature-Map maps 2N→N by construction. This
     is THE defining primitive of the LCNN; if it didn't halve, the trunk
     geometry (and the tiny param budget) would be wrong.
  3. mfm_is_elementwise_max    — MFM must be max(firstHalf, secondHalf), a real
     competitive selector, not a slice/mean/relu masquerading as one.
  4. gradcam_target_is_2d_map  — Grad-CAM does grads.mean(dim=[2,3]); the target
     layer must emit a 4D [B,C,H,W] spatial map, else explainability crashes.
  5. gradcam_runs_above_threshold / skips_below — conditional cost gate: a
     backward pass (hence FP32) only on threat frames, None on clean ones.
  6. batch_independence        — sample i's score must not depend on other rows
     in the batch (no cross-sample leakage through, e.g., a bad reshape).
  7. param_count_is_lean       — the LCNN must be small (CPU-real-time claim).
     Printed for the record and asserted under a sane ceiling.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config import Config  # noqa: E402
from backend.model import (  # noqa: E402
    DetectSynthNet,
    MaxFeatureMap,
    conditional_gradcam,
)


def _model() -> DetectSynthNet:
    torch.manual_seed(0)
    return DetectSynthNet(Config()).eval()


def test_forward_shape_and_range() -> None:
    """[B,2,64,32] → [B,1], every value a probability in [0,1]."""
    model = _model()
    x = torch.randn(4, 2, 64, 32)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (4, 1), out.shape
    assert torch.all(out >= 0.0) and torch.all(out <= 1.0), (
        f"outputs escaped [0,1]: min={out.min().item()}, max={out.max().item()}"
    )


def test_mfm_halves_channels() -> None:
    """MFM maps 2N channels → N for both conv maps and FC vectors."""
    mfm = MaxFeatureMap()
    conv_map = torch.randn(3, 48, 16, 8)   # [B, 2N, H, W], 2N=48
    assert mfm(conv_map).shape == (3, 24, 16, 8), mfm(conv_map).shape
    fc_vec = torch.randn(3, 128)           # [B, 2N], 2N=128
    assert mfm(fc_vec).shape == (3, 64), mfm(fc_vec).shape


def test_mfm_is_elementwise_max() -> None:
    """MFM must be the element-wise max of the two channel halves."""
    mfm = MaxFeatureMap()
    a = torch.tensor([[[[1.0]], [[9.0]], [[5.0]], [[2.0]]]])  # [1,4,1,1]
    # halves: [1,9] and [5,2]  →  max = [5,9]
    out = mfm(a)
    assert out.shape == (1, 2, 1, 1), out.shape
    assert out[0, 0, 0, 0].item() == 5.0, out[0, 0, 0, 0].item()
    assert out[0, 1, 0, 0].item() == 9.0, out[0, 1, 0, 0].item()


def test_gradcam_target_is_2d_map() -> None:
    """The Grad-CAM target must emit a 4D [B,C,H,W] spatial map."""
    model = _model()
    captured: dict[str, torch.Tensor] = {}
    h = model.gradcam_target_layer.register_forward_hook(
        lambda m, i, o: captured.__setitem__("v", o)
    )
    try:
        with torch.no_grad():
            model(torch.randn(1, 2, 64, 32))
    finally:
        h.remove()
    assert captured["v"].dim() == 4, captured["v"].shape
    # Spatial dims must be > 1 in both axes for a meaningful heatmap.
    assert captured["v"].shape[2] > 1 and captured["v"].shape[3] > 1, captured["v"].shape


def test_gradcam_runs_above_threshold_skips_below() -> None:
    """Grad-CAM returns a PNG when score ≥ threshold, None when below."""
    model = _model()
    x = torch.randn(1, 2, 64, 32)
    # Below threshold → None, no compute.
    assert conditional_gradcam(model, x, score=0.10, threshold=0.75) is None
    # Above threshold → a non-empty base64 string.
    out = conditional_gradcam(model, x, score=0.90, threshold=0.75)
    assert isinstance(out, str) and len(out) > 0, type(out)


def test_batch_independence() -> None:
    """A sample's score is identical alone or inside a batch (no leakage)."""
    model = _model()
    a = torch.randn(1, 2, 64, 32)
    b = torch.randn(1, 2, 64, 32)
    with torch.no_grad():
        alone = model(a)
        batched = model(torch.cat([a, b], dim=0))
    assert torch.allclose(alone[0], batched[0], atol=1e-6), (
        alone[0].item(), batched[0].item()
    )


def test_param_count_is_lean() -> None:
    """The LCNN must stay small — the CPU real-time claim depends on it."""
    model = _model()
    total = model.count_parameters()
    by = model.count_parameters_by_component()
    print(f"\n  LCNN parameters: {total:,}")
    for name, count in by.items():
        print(f"    {name}: {count:,}")
    assert by["TOTAL"] == total, (by["TOTAL"], total)
    # Sanity ceiling: a telephony LCNN is ~10^5–10^6 params, nowhere near
    # EfficientNet-B0's ~5.3M. Fail loudly if the trunk balloons.
    assert total < 2_000_000, f"model too large for the real-time claim: {total:,}"


def _run_all() -> int:
    tests = [
        test_forward_shape_and_range,
        test_mfm_halves_channels,
        test_mfm_is_elementwise_max,
        test_gradcam_target_is_2d_map,
        test_gradcam_runs_above_threshold_skips_below,
        test_batch_independence,
        test_param_count_is_lean,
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
