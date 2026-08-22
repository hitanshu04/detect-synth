"""
Detect-Synth — DetectSynthNet Neural Architecture (LFCC-LCNN)

Light CNN (LCNN) with Max-Feature-Map (MFM) activation — the recognized
ASVspoof anti-spoofing baseline — for real-time synthetic-voice detection over
telephony-grade (8kHz) audio, with conditional Grad-CAM explainability.

Why LCNN (see DECISION.md D2.1):
    The fused feature tensor [2, 64, 32] is a genuine 2D freq×time "image".
    A correct detector must reason over it *as* 2D. The prior design
    (EfficientNet-B0 → reshape [256,8,4]→[256,32] → causal TCN) flattened the
    8×4 freq×time grid into a fake 32-step "temporal" axis, so the TCN's
    "causality" was meaningless (it mixed frequency and time into one line) and
    EfficientNet's depthwise-separable convs are memory-bandwidth-bound (slow)
    on CPU — the exact environment this project targets. LCNN keeps everything
    2D, uses plain convs that vectorize well on CPU, and its MFM activation is a
    learnable competitive feature selector that suppresses noise and highlights
    the sparse, high-frequency artifacts vocoders leave behind.

Max-Feature-Map (MFM):
    Given a conv output with 2N channels, split into two N-channel halves and
    take the element-wise max → N channels. This is maxout with two pieces: a
    per-position, per-channel competition that (a) halves dimensionality (tiny
    model, less overfitting) and (b) acts as a data-driven feature selector,
    keeping only the more strongly-activated of each channel pair.

Architecture:

    Input: [B, 2, 64, 32]  (Log-Mel ⊕ LFCC fused image)
      │
      ▼  conv 5×5 → MFM → pool           [B, 48, 32, 16]
      ▼  conv 1×1 → MFM (NIN)            [B, 48, 32, 16]
      ▼  conv 3×3 → MFM → pool           [B, 64, 16,  8]
      ▼  conv 1×1 → MFM (NIN)            [B, 64, 16,  8]
      ▼  conv 3×3 → MFM   ← Grad-CAM     [B, 32, 16,  8]
      ▼  pool                            [B, 32,  8,  4]
      ▼  flatten → FC → MFM → BN → Drop  [B, 64]
      ▼  FC → Sigmoid                    [B, 1]   score ∈ [0,1]

Design decisions:
    - 1×1 "network-in-network" MFM convs (between spatial 3×3 stages) let the
      model recombine channels cheaply — standard in the LCNN baseline.
    - BatchNorm after each MFM stabilizes training on the wide dynamic range of
      log-spectral inputs.
    - Output is Sigmoid (a probability), so training uses nn.BCELoss.
    - Grad-CAM is an ISOLATED conditional function, NOT part of forward().
      It targets the last spatial MFM (the highest-level freq×time feature map
      before the head) and only runs when score ≥ threshold — zero cost on
      clean frames. It needs a backward pass, which is why serving stays FP32.

Reference: Lavrentyeva et al., "STC Antispoofing Systems for the ASVspoof2019
Challenge" (LCNN + MFM baseline).
"""

from __future__ import annotations

import base64
import io
import logging
from typing import Optional

import matplotlib
import matplotlib.cm as cm
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.functional as F
from PIL import Image

from backend.config import Config

# Force non-interactive matplotlib backend for server-side rendering.
# Prevents "Tcl_AsyncDelete: async handler deleted by the wrong thread" errors
# when rendering Grad-CAM heatmaps from async worker threads.
matplotlib.use("Agg")

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════
# §1  MAX-FEATURE-MAP ACTIVATION
# ═══════════════════════════════════════════════════════════════════


class MaxFeatureMap(nn.Module):
    
    """
    Max-Feature-Map (MFM) activation — the defining primitive of the LCNN.

    Splits the channel axis (dim=1) into two equal halves and returns their
    element-wise maximum, mapping 2N channels → N. This is maxout with two
    linear pieces: a learnable, per-position competition that halves the
    representation while keeping the stronger response of each channel pair.

    Works for BOTH conv maps [B, 2N, H, W] and FC vectors [B, 2N] because the
    split is always along dim=1. The preceding layer (Conv2d or Linear) must
    therefore emit an EVEN number of channels (2 × desired output width).

    Why it matters for anti-spoofing:
        Vocoder artifacts are sparse and localized in the spectrogram. MFM's
        competitive max suppresses the flat, uninformative background and lets
        channels specialize on the discriminative bins — a denoising feature
        selector baked into the activation, not a separate module.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        half_a, half_b = torch.chunk(x, 2, dim=1)
        return torch.max(half_a, half_b)


class OCAngularLayer(nn.Module):
    """One-class angular head: embedding → cos θ against a learnable centre.

    Replaces `Linear(fc, 1) + Sigmoid` when LCNN_USE_OC_SOFTMAX is on (D7.3).
    Holds a single direction `w` in embedding space. Both `w` and the incoming
    embedding are L2-normalized, so the output is exactly the cosine of the
    angle between them, bounded in [-1, 1] by construction.

    WHY AN ANGLE AND NOT A LOGIT. A logit head learns a separating hyperplane
    between "the bonafide I saw" and "the 6 attacks I saw", and nothing
    constrains where a 7th attack lands — it can fall on the bonafide side with
    high confidence, which is precisely what d62 did (worse than chance on four
    unseen attacks). An angular head learns a *centre* instead of a boundary:
    training pulls genuine speech inside a tight cone around w and pushes spoof
    outside a much wider one, so rejection is the default and an unseen attack
    has to actively resemble bonafide to slip through.

    IT REMOVES A PARAMETER. `Linear(fc, 1)` carries fc weights plus a bias;
    this carries fc weights and no bias, because an offset has no meaning once
    both vectors are normalized. That direction of travel matters here: every
    change in this project that ADDED capability made unseen-attack EER worse.
    """

    def __init__(self, embedding_dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(embedding_dim))
        # Same init family as the Linear it replaces; the scale is irrelevant
        # after normalization, only the direction survives.
        nn.init.normal_(self.weight, std=0.01)

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        """[B, D] embedding → [B, 1] cosine similarity in [-1, 1]."""
        w = F.normalize(self.weight, p=2, dim=0)          # [D]
        e = F.normalize(embedding, p=2, dim=1)            # [B, D]
        return (e @ w).unsqueeze(1)                       # [B, 1]


# ═══════════════════════════════════════════════════════════════════
# §2  DETECT-SYNTH LCNN CLASSIFIER
# ═══════════════════════════════════════════════════════════════════


class DetectSynthNet(nn.Module):
    """
    Detect-Synth LCNN classifier for synthetic-voice detection.

    A Light CNN with Max-Feature-Map activation applied over the fused
    dual-domain feature image [batch, 2, 64, 32] (Log-Mel ⊕ LFCC). The trunk
    is a stack of {Conv2d → MFM → (pool) → BN} blocks interleaved with 1×1
    network-in-network MFM convs; a small MFM fully-connected head produces a
    scalar synthetic probability.

    Contract (kept identical to the prior architecture so callers don't change):
        - forward([B, 2, 64, 32]) → [B, 1] in [0, 1], ending in Sigmoid.
        - `gradcam_target_layer` exposes the last spatial MFM (a [B,C,H,W] map).
        - count_parameters() / count_parameters_by_component() for logging.

    Args:
        config: Configuration object. If None, uses default Config().

    Example:
        >>> from backend.config import Config
        >>> model = DetectSynthNet(Config()).eval()
        >>> import torch
        >>> with torch.no_grad():
        ...     score = model(torch.randn(1, 2, 64, 32))
        >>> score.shape
        torch.Size([1, 1])
        >>> 0.0 <= score.item() <= 1.0
        True
    """

    def __init__(self, config: Config | None = None) -> None:
        super().__init__()

        self.config = config or Config()
        c1 = self.config.LCNN_CH1   # 48
        c2 = self.config.LCNN_CH2   # 64
        c3 = self.config.LCNN_CH3   # 32
        in_ch = self.config.FEATURE_CHANNELS  # 2

        # ─── Spatial feature trunk ────────────────────────────────
        # Each Conv2d emits 2× the post-MFM width; MaxFeatureMap halves it.
        # Three 2×2 pools take 64×32 → 32×16 → 16×8 → 8×4.
        # The MFM at index 15 (after the last 3×3 conv, before the final pool)
        # is the Grad-CAM target: the highest-level freq×time feature map.
        self.features = nn.Sequential(
            nn.Conv2d(in_ch, 2 * c1, kernel_size=5, stride=1, padding=2),  # 0
            MaxFeatureMap(),                                               # 1  → c1,64,32
            nn.MaxPool2d(2, 2),                                            # 2  → c1,32,16
            nn.BatchNorm2d(c1),                                            # 3
            nn.Conv2d(c1, 2 * c1, kernel_size=1, stride=1, padding=0),     # 4  NIN
            MaxFeatureMap(),                                              # 5  → c1,32,16
            nn.BatchNorm2d(c1),                                           # 6
            nn.Conv2d(c1, 2 * c2, kernel_size=3, stride=1, padding=1),    # 7
            MaxFeatureMap(),                                              # 8  → c2,32,16
            nn.MaxPool2d(2, 2),                                           # 9  → c2,16,8
            nn.BatchNorm2d(c2),                                           # 10
            nn.Conv2d(c2, 2 * c2, kernel_size=1, stride=1, padding=0),    # 11 NIN
            MaxFeatureMap(),                                             # 12 → c2,16,8
            nn.BatchNorm2d(c2),                                          # 13
            nn.Conv2d(c2, 2 * c3, kernel_size=3, stride=1, padding=1),   # 14
            MaxFeatureMap(),                                            # 15 → c3,16,8  ← Grad-CAM
            nn.MaxPool2d(2, 2),                                         # 16 → c3,8,4
            nn.BatchNorm2d(c3),                                         # 17
        )

        # Index of the last spatial MFM — Grad-CAM hooks attach here.
        self._gradcam_target_index: int = 15

        # ─── Optional length-agnostic pooling (DECISION.md D6.1) ──
        # Plain flatten makes the head width scale LINEARLY with the input's
        # time axis. At 500 ms (32 frames) the trunk emits [c3, 8, 4] → 1,024
        # features; at a 4 s context window (~250 frames) it emits [c3, 8, 31] →
        # ~7,900, inflating the first Linear ~8x and coupling the head to one
        # exact window length. Any later change to the window then silently
        # invalidates every checkpoint.
        #
        # Adaptive pooling decouples them: the trunk sees the whole window, the
        # head sees a fixed grid. AVG and MAX are concatenated deliberately —
        # average captures sustained spectral character, max preserves the
        # sparse, localised transients vocoders leave behind. Average alone over
        # a long window would smear exactly the evidence MFM exists to isolate.
        #
        # DEFAULT OFF: with LCNN_USE_ADAPTIVE_POOL=False the head is bit-for-bit
        # the previous flatten, so d42/d51 checkpoints still load unchanged.
        self._use_adaptive_pool: bool = bool(
            getattr(self.config, "LCNN_USE_ADAPTIVE_POOL", False)
        )
        if self._use_adaptive_pool:
            pf = int(getattr(self.config, "LCNN_POOL_FREQ", 4))
            pt = int(getattr(self.config, "LCNN_POOL_TIME", 4))
            self.pool_avg = nn.AdaptiveAvgPool2d((pf, pt))
            self.pool_max = nn.AdaptiveMaxPool2d((pf, pt))
        else:
            self.pool_avg = None
            self.pool_max = None

        # ─── Flatten width (computed, not hardcoded) ──────────────
        # A dummy forward through the trunk makes the head robust to any
        # config geometry change — no magic number to drift out of sync.
        with torch.no_grad():
            dummy = torch.zeros(
                1, in_ch,
                self.config.FEATURE_FREQ_BINS,   # 64
                self.config.FEATURE_TIME_FRAMES,  # 32 @500ms, ~250 @4s
            )
            flat_dim = self._head_input(self.features(dummy)).shape[1]

        # ─── Classification head (MFM FC) ─────────────────────────
        # Split into embedding + output stages so the one-class objective can
        # reach the embedding (D7.3). Concatenated, the two stages are the exact
        # module sequence the head has always had, in the same order — so the
        # state_dict keys and shapes are unchanged and every existing
        # checkpoint still loads with strict=True.
        fc = self.config.LCNN_FC_DIM  # 64
        self._use_oc_softmax = bool(self.config.LCNN_USE_OC_SOFTMAX)
        embedding_stage = [
            nn.Linear(flat_dim, 2 * fc),
            MaxFeatureMap(),          # → fc
            nn.BatchNorm1d(fc),
            nn.Dropout(self.config.DROPOUT_RATE),
        ]
        output_stage = (
            [OCAngularLayer(fc)] if self._use_oc_softmax
            else [nn.Linear(fc, 1), nn.Sigmoid()]
        )
        self.classifier = nn.Sequential(*embedding_stage, *output_stage)
        self._embedding_depth = len(embedding_stage)

    def _head_input(self, spatial: torch.Tensor) -> torch.Tensor:
        """Trunk output → flat vector for the classifier.

        Kept as one method so __init__'s dummy forward and forward() can never
        disagree about the head's input width — the class of drift that a
        hardcoded flat_dim invites.
        """
        if self._use_adaptive_pool:
            return torch.cat(
                [self.pool_avg(spatial), self.pool_max(spatial)], dim=1
            ).flatten(1)
        return spatial.flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        [B, 2, F, T] → trunk → pool/flatten → head → [B, 1].

        With adaptive pooling enabled the time axis T may be any length, so the
        same weights serve a 500 ms chunk or a 4 s context window.

        Args:
            x: Dual-domain feature tensor [batch, 2, FEATURE_FREQ_BINS, T].

        Returns:
            Synthetic scores [batch, 1] in [0.0, 1.0] — higher = more
            synthetic, under BOTH objectives. The serving path (smoothing,
            thresholds, verdicts) is therefore identical either way.
        """
        spatial = self.features(x)              # [B, c3, F', T']
        flat = self._head_input(spatial)        # [B, flat_dim]
        out = self.classifier(flat)             # [B, 1]
        if self._use_oc_softmax:
            # cos θ ∈ [-1, 1], where +1 means "at the bonafide centre".
            # (1 - cos)/2 maps that to [0, 1] with higher = more synthetic:
            # order-preserving, so EER is mathematically unchanged, and it
            # keeps one score convention across both objectives (D7.3).
            # NOT a calibrated probability — thresholds are set empirically by
            # calibrate_thresholds.py, which is how they were always derived.
            out = (1.0 - out) * 0.5
        return out

    def forward_cos(self, x: torch.Tensor) -> torch.Tensor:
        """[B, 2, F, T] → raw cos θ [B, 1]. One-class training only (D7.3).

        The OC-Softmax loss is defined on the angle itself, and forward()
        applies a monotone remap on top of it. Training on the remapped value
        would silently change both margins and the effective scale, so the loss
        is given the untouched cosine.
        """
        if not self._use_oc_softmax:
            raise RuntimeError(
                "forward_cos() requires LCNN_USE_OC_SOFTMAX=True; this model "
                "was built with the sigmoid head, whose output is a "
                "probability, not an angle."
            )
        spatial = self.features(x)
        flat = self._head_input(spatial)
        return self.classifier(flat)

    @property
    def gradcam_target_layer(self) -> nn.Module:
        """
        The convolutional-stage activation targeted by Grad-CAM: the last
        spatial MFM, i.e. the highest-level freq×time feature map before the
        fully-connected head. Grad-CAM visualizes which time-frequency bins
        most increased the synthetic score.
        """
        return self.features[self._gradcam_target_index]

    def count_parameters(self) -> int:
        """Total trainable parameter count."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def count_parameters_by_component(self) -> dict[str, int]:
        """Trainable parameter count broken down by component."""
        components = {
            "features (LCNN trunk)": sum(
                p.numel() for p in self.features.parameters() if p.requires_grad
            ),
            "classifier (MFM FC head)": sum(
                p.numel() for p in self.classifier.parameters() if p.requires_grad
            ),
        }
        components["TOTAL"] = sum(components.values())
        return components


# ═══════════════════════════════════════════════════════════════════
# §3  CONDITIONAL GRAD-CAM EXPLAINABILITY
# ═══════════════════════════════════════════════════════════════════


def gradcam_cells(
    model: DetectSynthNet,
    input_tensor: torch.Tensor,
) -> Optional[dict]:
    """
    The Grad-CAM map as NUMBERS, at the resolution it is actually computed at.

    D7.20 — WHY THIS EXISTS ALONGSIDE THE PNG. conditional_gradcam() renders
    the map by bilinear-upsampling it, applying the JET colormap, and emitting
    a 32x64 PNG, which the browser then stretches to roughly 1380px wide. But
    the map the network actually produces is the spatial extent of the last
    conv stage — measured 32x15, i.e. 480 numbers. So the image on screen is
    480 real values smoothed across ~3.8 million pixels, a ~40x upscale in
    each direction, and it reads as a lava lamp: continuous, organic, and
    suggesting a precision the model does not have.

    (The docstring on gradcam_target_layer says 16x8. That is stale — the
    shape depends on which fusion member Grad-CAM is attributed to, and the
    16 kHz member yields 32x15. Never hardcode it; read `rows`/`cols`.)

    That is not a rendering bug to fix with sharper interpolation; the blur is
    an honest consequence of upscaling. The fix is to stop upscaling and show
    the 128 cells as cells — a discrete grid over (frequency x time), which is
    what the quantity IS. A viewer can then see both the evidence and its true
    resolution, and cannot mistake smoothing for detail.

    Returns {"grid": [[float]], "rows": H, "cols": W} with values in [0, 1],
    row 0 = highest frequency band (so it renders like a spectrogram), or None
    if the backward pass fails.
    """
    cam = _compute_cam(model, input_tensor)
    if cam is None:
        return None
    # Row 0 must be the HIGH-frequency band: spectrograms are read with
    # frequency increasing upward, and vocoder artifacts live up top. The conv
    # map comes out with row 0 = low, so flip once, here, rather than leaving
    # every consumer to remember.
    grid = cam[::-1, :]
    return {
        "grid": [[round(float(v), 4) for v in row] for row in grid],
        "rows": int(grid.shape[0]),
        "cols": int(grid.shape[1]),
    }


def _compute_cam(
    model: DetectSynthNet,
    input_tensor: torch.Tensor,
) -> "Optional[np.ndarray]":
    """Shared Grad-CAM core: returns the normalized [H, W] map, or None."""
    activations: dict[str, torch.Tensor] = {}
    gradients: dict[str, torch.Tensor] = {}
    target_layer = model.gradcam_target_layer

    def save_activation(module, inp, output):
        activations["value"] = output.detach()

    def save_gradient(module, grad_input, grad_output):
        gradients["value"] = grad_output[0].detach()

    fwd_hook = target_layer.register_forward_hook(save_activation)
    bwd_hook = target_layer.register_full_backward_hook(save_gradient)
    try:
        grad_input = input_tensor.detach().clone().requires_grad_(True)
        output = model(grad_input)
        model.zero_grad()
        output.backward()

        grads = gradients["value"]
        acts = activations["value"]
        weights = grads.mean(dim=[2, 3], keepdim=True)
        cam = F.relu((weights * acts).sum(dim=1, keepdim=True))

        cam_min, cam_max = cam.min(), cam.max()
        if (cam_max - cam_min) > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = torch.zeros_like(cam)
        return cam.squeeze().cpu().numpy()
    except Exception:
        # Same reasoning as conditional_gradcam's handler: never crash
        # inference, never fail silently.
        logger.warning(
            "Grad-CAM computation failed; explainability is degraded.",
            exc_info=True,
        )
        return None
    finally:
        fwd_hook.remove()
        bwd_hook.remove()


def conditional_gradcam(
    model: DetectSynthNet,
    input_tensor: torch.Tensor,
    score: float,
    threshold: float = 0.75,
) -> Optional[str]:
    """
    Generate a Grad-CAM heatmap ONLY when the threat score exceeds the
    threshold. Returns a base64-encoded PNG string, or None.

    This function is ISOLATED from forward(). Normal inference runs under
    torch.no_grad() for speed; Grad-CAM is a SEPARATE, conditional post-process
    that re-runs the forward pass WITH gradient tracking only on threat frames.
    Because it needs a backward pass, the served model must stay FP32 (a reason
    INT8 is not used — see DECISION.md).

    Grad-CAM algorithm:
        1. Forward hook on the target layer → save activations.
        2. Backward hook on the target layer → save gradients.
        3. Forward with grad → score; backward → gradients at the target.
        4. Channel-wise mean of gradients → importance weights.
        5. Weighted sum of activation maps → ReLU → normalize to [0, 1].
        6. Resize to the spectrogram grid → JET colormap → base64 PNG.

    Args:
        model:        DetectSynthNet in eval mode.
        input_tensor: Feature tensor [1, 2, 64, 32] on the model's device.
        score:        Raw synthetic probability from the no-grad forward pass.
        threshold:    Minimum score to trigger Grad-CAM (Config.GRADCAM_THRESHOLD).

    Returns:
        Base64 PNG heatmap string, or None if score < threshold.
    """
    # ─── Conditional gate: zero compute on clean frames ───────────
    if score < threshold:
        return None

    # ─── Hook storage ─────────────────────────────────────────────
    activations: dict[str, torch.Tensor] = {}
    gradients: dict[str, torch.Tensor] = {}

    target_layer = model.gradcam_target_layer

    def save_activation(
        module: nn.Module,
        inp: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        """Forward hook: capture feature-map activations."""
        activations["value"] = output.detach()

    def save_gradient(
        module: nn.Module,
        grad_input: tuple[torch.Tensor | None, ...],
        grad_output: tuple[torch.Tensor, ...],
    ) -> None:
        """Backward hook: capture feature-map gradients."""
        gradients["value"] = grad_output[0].detach()

    fwd_hook = target_layer.register_forward_hook(save_activation)
    bwd_hook = target_layer.register_full_backward_hook(save_gradient)

    try:
        # ─── Forward pass (with gradient tracking) ────────────────
        grad_input = input_tensor.detach().clone().requires_grad_(True)
        output = model(grad_input)

        # ─── Backward pass ────────────────────────────────────────
        model.zero_grad()
        output.backward()

        # ─── Grad-CAM computation ─────────────────────────────────
        grads = gradients["value"]  # [1, C, H, W]  (H×W = 16×8 for the LCNN)
        acts = activations["value"]  # [1, C, H, W]

        # Channel-wise importance: mean gradient per channel.
        weights = grads.mean(dim=[2, 3], keepdim=True)  # [1, C, 1, 1]

        # Weighted combination of activation maps → ReLU (keep positive drivers).
        cam = (weights * acts).sum(dim=1, keepdim=True)  # [1, 1, H, W]
        cam = F.relu(cam)

        # Normalize to [0, 1].
        cam_min = cam.min()
        cam_max = cam.max()
        if (cam_max - cam_min) > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = torch.zeros_like(cam)

        # ─── Heatmap rendering ────────────────────────────────────
        cam_np = cam.squeeze().cpu().numpy()  # [H, W]

        # Resize to the spectrogram grid [64, 32] (freq × time).
        cam_pil = Image.fromarray((cam_np * 255).astype(np.uint8))
        cam_resized = np.array(
            cam_pil.resize((32, 64), Image.BILINEAR)  # (width, height) in PIL
        )

        colormap = cm.jet
        heatmap_rgba = colormap(cam_resized / 255.0)  # [64, 32, 4]
        heatmap_rgb = (heatmap_rgba[:, :, :3] * 255).astype(np.uint8)

        img = Image.fromarray(heatmap_rgb)
        buffer = io.BytesIO()
        img.save(buffer, format="PNG", optimize=True)
        buffer.seek(0)
        return base64.b64encode(buffer.getvalue()).decode("utf-8")

    except Exception:
        # Explainability is best-effort: a failed heatmap must never take down
        # inference, so we still swallow the exception and return None.
        #
        # BUT it must not be swallowed SILENTLY. This bare `except` previously
        # hid a real `NameError` — a refactor dropped `from PIL import Image`,
        # so Grad-CAM returned None on every single frame and looked exactly
        # like "no threat detected". It was only caught because a unit test
        # asserted a heatmap WAS produced above the threshold; in production it
        # would have degraded silently and indefinitely.
        #
        # Same failure mode as DECISION.md D5.4: a silent wrong answer is worse
        # than a crash, because nothing prompts anyone to look. Logging with
        # exc_info keeps the safety of never crashing while making the failure
        # discoverable.
        logger.warning(
            "Grad-CAM generation failed; returning no heatmap. Inference is "
            "unaffected, but explainability is degraded until this is fixed.",
            exc_info=True,
        )
        return None

    finally:
        # ─── Hook cleanup — always, even on exception ─────────────
        fwd_hook.remove()
        bwd_hook.remove()


