"""
Detect-Synth — DetectSynthNet Neural Architecture

Hybrid EfficientNet-B0 (CNN) + Dilated 1D Causal TCN classifier with
conditional Grad-CAM explainability for real-time synthetic voice detection
over telephony-grade audio.

Architecture Overview:

    Input: [batch, 2, 64, 32]  (Dual-domain fused spectrogram)
           │
           ▼
    ┌─────────────────────────────────────────────┐
    │  Modified EfficientNet-B0 Backbone           │
    │  Conv1 reconfigured: 3→2 input channels      │
    │  Truncated at Stage 3 for [8,4] spatial grid │
    │  Output: [batch, 40, 8, 4]                   │
    └─────────────┬───────────────────────────────┘
                  │
                  ▼
    ┌─────────────────────────────────────────────┐
    │  Spatial Projection Head                     │
    │  Conv2d(40→128→256) with BN + GELU           │
    │  Output: [batch, 256, 8, 4]                  │
    │  ← Grad-CAM hooks attach HERE                │
    └─────────────┬───────────────────────────────┘
                  │
                  ▼ Reshape: [batch, 256, 8×4] = [batch, 256, 32]
    ┌─────────────────────────────────────────────┐
    │  Dilated 1D Causal TCN                       │
    │  Channel projection: 256→128                 │
    │  3 residual blocks (dilations: 1, 2, 4)      │
    │  Causal left-padding, GELU, Dropout          │
    │  Global average pooling → [batch, 128]       │
    └─────────────┬───────────────────────────────┘
                  │
                  ▼
    ┌─────────────────────────────────────────────┐
    │  Classification Head                         │
    │  FC(128→64) → GELU → Dropout(0.3)            │
    │  FC(64→1)   → Sigmoid                        │
    │  Output: scalar [0.0 → 1.0]                  │
    └─────────────────────────────────────────────┘

Design Decisions:
    - EfficientNet-B0 truncated at Stage 3 because our input (64×32) is
      much smaller than ImageNet (224×224). Going deeper would collapse
      spatial dimensions below useful resolution.
    - TCN chosen over LSTM/GRU for O(n) parallel computation and causal
      padding guaranteeing no future-frame leakage in streaming mode.
    - GELU activation (vs ReLU) provides smoother gradients and is
      standard in modern transformer/attention-free architectures.
    - Grad-CAM is an ISOLATED conditional function — it is NOT part of
      the model's forward() pass. Backward hooks are only registered
      when score >= 0.75, ensuring zero compute on clean frames.

Reference: docs/ARCHITECTURE.md §7 — Neural Architecture
Reference: DETECT-SYNTH.docx §2.1 — QUANTIZED EFFICIENTNET-TCN HYBRID
"""

from __future__ import annotations

import base64
import io
from typing import Optional

import matplotlib
import matplotlib.cm as cm
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision.models import efficientnet_b0

from backend.config import Config

# Force non-interactive matplotlib backend for server-side rendering.
# This prevents "Tcl_AsyncDelete: async handler deleted by the wrong thread"
# errors when generating Grad-CAM heatmaps from async worker threads.
matplotlib.use("Agg")


# ═══════════════════════════════════════════════════════════════════
# §1  CAUSAL CONVOLUTION PRIMITIVE
# ═══════════════════════════════════════════════════════════════════


class CausalConv1d(nn.Module):
    """
    1D Causal Convolution with asymmetric left-only zero-padding.

    Standard Conv1d with symmetric padding allows each output timestep
    to "see" future inputs — violating causality for streaming inference.
    This module pads ONLY on the left side, ensuring each output position
    depends exclusively on current and past input positions.

    Padding calculation:
        left_pad = (kernel_size - 1) × dilation
        right_pad = 0

    For kernel_size=3, dilation=4:
        left_pad = (3-1) × 4 = 8
        Receptive field per output: 9 timesteps into the past

    Args:
        in_channels:  Number of input channels.
        out_channels: Number of output channels.
        kernel_size:  Convolution kernel width.
        dilation:     Dilation factor for exponential receptive field growth.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        self.left_padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            dilation=dilation,
            padding=0,  # We handle padding manually
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape [batch, channels, seq_len].

        Returns:
            Causally convolved tensor of same shape [batch, out_channels, seq_len].
        """
        # F.pad format: (left, right) for last dimension
        x_padded = F.pad(x, (self.left_padding, 0))
        return self.conv(x_padded)


# ═══════════════════════════════════════════════════════════════════
# §2  TCN RESIDUAL BLOCK
# ═══════════════════════════════════════════════════════════════════


class TCNResidualBlock(nn.Module):
    """
    Single residual block of the Temporal Convolutional Network.

    Architecture:
        Input ──┐
                ├──► CausalConv1d → BN → GELU → Dropout
                │                                  │
                │    CausalConv1d → BN → GELU → Dropout
                │                                  │
                └──────── Residual Addition ◄───────┘
                                  │
                               Output

    Each block applies TWO causal convolutions with the same dilation
    factor, allowing the network to learn complex temporal patterns at
    each dilation scale before the residual connection stabilizes
    gradient flow.

    The residual connection is identity (no 1×1 conv) because input
    and output channel dimensions are equal within all blocks.

    Args:
        channels:    Number of input/output channels (must be equal).
        kernel_size: Convolution kernel width.
        dilation:    Dilation factor for this block's receptive field.
        dropout:     Dropout probability after each activation.
    """

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ) -> None:
        super().__init__()

        self.causal_conv1 = CausalConv1d(channels, channels, kernel_size, dilation)
        self.bn1 = nn.BatchNorm1d(channels)

        self.causal_conv2 = CausalConv1d(channels, channels, kernel_size, dilation)
        self.bn2 = nn.BatchNorm1d(channels)

        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor [batch, channels, seq_len].

        Returns:
            Output tensor [batch, channels, seq_len] with residual.
        """
        residual = x

        out = self.causal_conv1(x)
        out = self.bn1(out)
        out = self.activation(out)
        out = self.dropout(out)

        out = self.causal_conv2(out)
        out = self.bn2(out)
        out = self.activation(out)
        out = self.dropout(out)

        # Residual connection — identity shortcut (no projection needed
        # because in_channels == out_channels for all blocks)
        return out + residual


# ═══════════════════════════════════════════════════════════════════
# §3  TEMPORAL CONVOLUTIONAL NETWORK
# ═══════════════════════════════════════════════════════════════════


class TemporalConvNet(nn.Module):
    """
    Stack of dilated causal TCN residual blocks with input channel
    projection and global temporal average pooling.

    The TCN processes the CNN's spatial feature grid as a 1D temporal
    sequence, capturing sequential dependencies across time-frequency
    positions with an exponentially growing receptive field:

        Block 0 (dilation=1): receptive field = 5 timesteps
        Block 1 (dilation=2): receptive field = 13 timesteps
        Block 2 (dilation=4): receptive field = 29 timesteps

    For a 32-step sequence (from CNN's 8×4 spatial grid), the full
    TCN receptive field (29 steps) covers ~91% of the sequence,
    enabling near-global temporal context without attention overhead.

    Args:
        in_channels:  Input channel dimension (from CNN spatial features).
        tcn_channels: Internal TCN channel width (output dimension).
        kernel_size:  Causal convolution kernel width.
        dilations:    Tuple of dilation factors, one per residual block.
        dropout:      Dropout probability within each block.
    """

    def __init__(
        self,
        in_channels: int,
        tcn_channels: int,
        kernel_size: int,
        dilations: tuple[int, ...],
        dropout: float,
    ) -> None:
        super().__init__()

        # Channel projection: match CNN output channels to TCN width
        # Uses 1×1 convolution (pointwise) for efficient linear transform
        self.input_projection = nn.Sequential(
            nn.Conv1d(in_channels, tcn_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(tcn_channels),
            nn.GELU(),
        )

        # Stack of dilated residual blocks
        self.blocks = nn.ModuleList([
            TCNResidualBlock(
                channels=tcn_channels,
                kernel_size=kernel_size,
                dilation=d,
                dropout=dropout,
            )
            for d in dilations
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor [batch, in_channels, seq_len].

        Returns:
            Temporal feature vector [batch, tcn_channels] after global
            average pooling over the sequence dimension.
        """
        # Project input channels to TCN width
        x = self.input_projection(x)  # [batch, tcn_channels, seq_len]

        # Pass through dilated residual blocks
        for block in self.blocks:
            x = block(x)  # [batch, tcn_channels, seq_len]

        # Global average pooling: collapse temporal dimension
        # This aggregates information from all timesteps into a
        # fixed-length vector regardless of input sequence length.
        return x.mean(dim=-1)  # [batch, tcn_channels]


# ═══════════════════════════════════════════════════════════════════
# §4  DETECT-SYNTH MAIN CLASSIFIER
# ═══════════════════════════════════════════════════════════════════


class DetectSynthNet(nn.Module):
    """
    Detect-Synth hybrid neural classifier for synthetic voice detection.

    Combines a Modified EfficientNet-B0 CNN backbone for spatial vocoder
    artifact detection with a Dilated 1D Causal TCN for temporal prosody
    evaluation, followed by a classification head producing a scalar
    synthetic probability score.

    The model is designed for:
        - Telephony-grade input (8kHz, dual-domain fused spectrograms)
        - CPU-first inference with INT8 dynamic quantization support
        - Streaming-compatible causal temporal processing
        - Hardware-agnostic device execution (CUDA / MPS / CPU)

    EfficientNet-B0 Modification:
        The standard EfficientNet-B0 accepts 3-channel RGB images (224×224).
        We modify it by:
        1. Replacing the stem Conv2d input channels from 3 → 2
           (matching our Log-Mel + LFCC dual-channel tensor)
        2. Truncating the backbone at Stage 3 (features[0:4])
           to preserve [8, 4] spatial resolution for our [64, 32] input
           (going deeper would collapse spatial dims below useful resolution)
        3. Adding a projection head (40 → 256 channels) to match the
           SSOT-specified CNN output dimensionality

    Args:
        config: Configuration object. If None, uses default Config().

    Input:
        Tensor of shape [batch, 2, 64, 32] — dual-domain fused spectrogram
        from TelephonyFeatureFusionEngine.

    Output:
        Tensor of shape [batch, 1] — synthetic probability score in [0.0, 1.0].
        0.0 = Genuine speech, 1.0 = Synthetic speech.

    Example:
        >>> from backend.config import Config
        >>> config = Config()
        >>> model = DetectSynthNet(config).to(config.DEVICE).eval()
        >>> features = torch.randn(1, 2, 64, 32, device=config.DEVICE)
        >>> with torch.no_grad():
        ...     score = model(features)
        >>> score.shape
        torch.Size([1, 1])
        >>> 0.0 <= score.item() <= 1.0
        True
    """

    def __init__(self, config: Config | None = None) -> None:
        super().__init__()

        self.config = config or Config()

        # ─── CNN Backbone: Truncated EfficientNet-B0 ──────────────
        #
        # We use features[0:4] of the standard EfficientNet-B0:
        #   [0] Stem ConvBNAct:    [B, 2, 64, 32] → [B, 32, 32, 16]
        #   [1] MBConv (stride=1): [B, 32, 32, 16] → [B, 16, 32, 16]
        #   [2] MBConv (stride=2): [B, 16, 32, 16] → [B, 24, 16, 8]
        #   [3] MBConv (stride=2): [B, 24, 16, 8]  → [B, 40, 8, 4]
        #
        # After 3 stride-2 operations: 64→32→16→8 (height), 32→16→8→4 (width)
        # Spatial output: [8, 4] — matches SSOT specification exactly.
        #
        base_model = efficientnet_b0(weights=None)
        backbone_layers = list(base_model.features[:4])

        # Reconfigure stem Conv2d: 3 input channels → 2 input channels
        # EfficientNet stem: Conv2d(3, 32, 3, stride=2, padding=1, bias=False)
        original_stem_conv = backbone_layers[0][0]
        backbone_layers[0][0] = nn.Conv2d(
            in_channels=self.config.FEATURE_CHANNELS,  # 2 (Log-Mel + LFCC)
            out_channels=original_stem_conv.out_channels,  # 32
            kernel_size=original_stem_conv.kernel_size,  # (3, 3)
            stride=original_stem_conv.stride,  # (2, 2)
            padding=original_stem_conv.padding,  # (1, 1)
            bias=False,  # BN follows — no bias needed
        )

        self.backbone = nn.Sequential(*backbone_layers)
        self._backbone_out_channels: int = 40  # EfficientNet-B0 Stage 3 output

        # ─── Spatial Projection Head ──────────────────────────────
        #
        # Projects backbone output from 40 → 256 channels via two
        # pointwise (1×1) convolutions with intermediate GELU activation.
        #
        # The LAST Conv2d in this sequence is the Grad-CAM target layer.
        # Grad-CAM hooks attach here to capture the highest-level spatial
        # feature activations before they are reshaped for the TCN.
        #
        self.projection = nn.Sequential(
            nn.Conv2d(
                self._backbone_out_channels, 128,
                kernel_size=1, bias=False,
            ),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Conv2d(
                128, self.config.CNN_OUTPUT_CHANNELS,
                kernel_size=1, bias=False,
            ),  # ← Grad-CAM target (index 3)
            nn.BatchNorm2d(self.config.CNN_OUTPUT_CHANNELS),
            nn.GELU(),
        )

        # Store reference to Grad-CAM target layer for hook registration
        self._gradcam_target_layer: nn.Module = self.projection[3]

        # ─── Temporal Convolutional Network ───────────────────────
        #
        # The CNN output [batch, 256, 8, 4] is reshaped to a 1D sequence
        # [batch, 256, 32] by flattening the spatial grid (8×4 = 32 steps).
        # The TCN then processes this as a temporal sequence with dilated
        # causal convolutions.
        #
        self.tcn = TemporalConvNet(
            in_channels=self.config.CNN_OUTPUT_CHANNELS,  # 256
            tcn_channels=self.config.TCN_CHANNELS,  # 128
            kernel_size=self.config.TCN_KERNEL_SIZE,  # 3
            dilations=self.config.TCN_DILATIONS,  # (1, 2, 4)
            dropout=self.config.DROPOUT_RATE,  # 0.3
        )

        # ─── Classification Head ─────────────────────────────────
        #
        # Two-layer MLP with GELU activation and dropout for
        # regularization, ending in Sigmoid for probability output.
        #
        self.classifier = nn.Sequential(
            nn.Linear(self.config.TCN_CHANNELS, self.config.CLASSIFIER_HIDDEN),
            nn.GELU(),
            nn.Dropout(self.config.DROPOUT_RATE),
            nn.Linear(self.config.CLASSIFIER_HIDDEN, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the complete CNN-TCN-Classifier pipeline.

        Data flow:
            [B, 2, 64, 32] → CNN → [B, 256, 8, 4]
                           → Reshape → [B, 256, 32]
                           → TCN → [B, 128]
                           → Classifier → [B, 1]

        Args:
            x: Dual-domain feature tensor of shape [batch, 2, 64, 32].

        Returns:
            Synthetic probability scores of shape [batch, 1].
            Values in range [0.0, 1.0].
        """
        batch_size = x.size(0)

        # ─── Stage 1: CNN Spatial Feature Extraction ──────────────
        # [batch, 2, 64, 32] → [batch, 40, 8, 4]
        spatial = self.backbone(x)

        # ─── Stage 2: Channel Projection ──────────────────────────
        # [batch, 40, 8, 4] → [batch, 256, 8, 4]
        spatial = self.projection(spatial)

        # ─── Stage 3: Spatial → Temporal Reshape ──────────────────
        # Flatten the [8, 4] spatial grid into a 32-step sequence.
        # Each "timestep" corresponds to a spatial position in the
        # spectrogram feature map. The TCN learns dependencies across
        # these positions via dilated causal convolutions.
        # [batch, 256, 8, 4] → [batch, 256, 32]
        temporal_seq = spatial.reshape(
            batch_size, self.config.CNN_OUTPUT_CHANNELS, -1
        )

        # ─── Stage 4: Temporal Processing ─────────────────────────
        # [batch, 256, 32] → project → [batch, 128, 32] → pool → [batch, 128]
        temporal_features = self.tcn(temporal_seq)

        # ─── Stage 5: Classification ──────────────────────────────
        # [batch, 128] → FC → GELU → Dropout → FC → Sigmoid → [batch, 1]
        score = self.classifier(temporal_features)

        return score

    @property
    def gradcam_target_layer(self) -> nn.Module:
        """
        Returns the convolutional layer targeted by Grad-CAM hooks.

        This is the last Conv2d in the spatial projection head —
        the highest-level spatial feature representation before
        temporal processing. Grad-CAM visualizes which spatial
        regions (time-frequency bins) most influenced the model's
        synthetic detection decision.
        """
        return self._gradcam_target_layer

    def count_parameters(self) -> int:
        """
        Count total trainable parameters in the model.

        Returns:
            Integer count of all parameters with requires_grad=True.
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def count_parameters_by_component(self) -> dict[str, int]:
        """
        Count trainable parameters broken down by major component.

        Returns:
            Dictionary mapping component name → parameter count.
        """
        components = {
            "backbone (EfficientNet-B0 truncated)": sum(
                p.numel() for p in self.backbone.parameters() if p.requires_grad
            ),
            "projection (spatial head)": sum(
                p.numel() for p in self.projection.parameters() if p.requires_grad
            ),
            "tcn (temporal conv net)": sum(
                p.numel() for p in self.tcn.parameters() if p.requires_grad
            ),
            "classifier (FC head)": sum(
                p.numel() for p in self.classifier.parameters() if p.requires_grad
            ),
        }
        components["TOTAL"] = sum(components.values())
        return components


# ═══════════════════════════════════════════════════════════════════
# §5  CONDITIONAL GRAD-CAM EXPLAINABILITY
# ═══════════════════════════════════════════════════════════════════


def conditional_gradcam(
    model: DetectSynthNet,
    input_tensor: torch.Tensor,
    score: float,
    threshold: float = 0.75,
) -> Optional[str]:
    """
    Generate a Grad-CAM heatmap ONLY when the threat score exceeds
    the threshold. Returns a base64-encoded PNG string or None.

    This function is ISOLATED from the model's forward() pass.
    During normal inference, the model runs under torch.no_grad()
    for maximum speed. Grad-CAM is a SEPARATE, conditional post-process
    that re-runs the forward pass WITH gradient tracking only when
    a threat frame is detected.

    Compute savings (from docs/BENCHMARKS.md §7):
        - Normal traffic (>95% genuine): 0ms (function returns None immediately)
        - Threat frame (score ≥ 0.75):   ~15ms (backward + heatmap render)
        - Amortized savings:             95% of explainability compute eliminated

    Grad-CAM Algorithm:
        1. Register forward hook on target conv layer → save activations
        2. Register backward hook on target conv layer → save gradients
        3. Forward pass with gradient tracking → get output score
        4. Backward pass → propagate gradients to target layer
        5. Compute channel-wise mean of gradients → importance weights
        6. Weighted sum of activation maps → ReLU → normalize to [0, 1]
        7. Resize to spectrogram dimensions → apply JET colormap
        8. Encode as base64 PNG for WebSocket transmission

    Args:
        model:        The DetectSynthNet model instance (must be in eval mode).
        input_tensor: Feature tensor of shape [1, 2, 64, 32].
                      Must be on the same device as the model.
        score:        The raw synthetic probability score from the model's
                      forward pass (already computed under torch.no_grad).
        threshold:    Minimum score to trigger Grad-CAM computation.
                      Default: 0.75 (from Config.GRADCAM_THRESHOLD).

    Returns:
        Base64-encoded PNG string of the heatmap overlay, or None if
        score < threshold.

    Note:
        This function temporarily enables gradient tracking for the
        backward pass. All hooks are cleaned up in a finally block
        to prevent memory leaks even if an exception occurs.
    """
    # ─── Conditional Gate: Zero compute on clean frames ───────────
    if score < threshold:
        return None

    # ─── Hook Storage ─────────────────────────────────────────────
    activations: dict[str, torch.Tensor] = {}
    gradients: dict[str, torch.Tensor] = {}

    target_layer = model.gradcam_target_layer

    def save_activation(
        module: nn.Module,
        input: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        """Forward hook: capture feature map activations."""
        activations["value"] = output.detach()

    def save_gradient(
        module: nn.Module,
        grad_input: tuple[torch.Tensor | None, ...],
        grad_output: tuple[torch.Tensor, ...],
    ) -> None:
        """Backward hook: capture feature map gradients."""
        gradients["value"] = grad_output[0].detach()

    # Register hooks on the target convolutional layer
    fwd_hook = target_layer.register_forward_hook(save_activation)
    bwd_hook = target_layer.register_full_backward_hook(save_gradient)

    try:
        # ─── Forward Pass (with gradient tracking) ────────────────
        # Clone input to avoid mutating the original tensor.
        # Enable gradient tracking for the backward pass.
        grad_input = input_tensor.detach().clone().requires_grad_(True)
        output = model(grad_input)

        # ─── Backward Pass ────────────────────────────────────────
        model.zero_grad()
        output.backward()

        # ─── Grad-CAM Computation ─────────────────────────────────
        grads = gradients["value"]  # [1, C, H, W] = [1, 256, 8, 4]
        acts = activations["value"]  # [1, C, H, W] = [1, 256, 8, 4]

        # Channel-wise importance weights: mean gradient per channel
        # High mean gradient → this channel strongly influences the output
        weights = grads.mean(dim=[2, 3], keepdim=True)  # [1, C, 1, 1]

        # Weighted combination of activation maps
        cam = (weights * acts).sum(dim=1, keepdim=True)  # [1, 1, H, W]

        # ReLU: only keep positive contributions
        # (we want regions that INCREASE the synthetic score)
        cam = F.relu(cam)

        # Normalize to [0.0, 1.0] range
        cam_min = cam.min()
        cam_max = cam.max()
        if (cam_max - cam_min) > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = torch.zeros_like(cam)

        # ─── Heatmap Rendering ────────────────────────────────────
        # Convert to numpy and resize to spectrogram dimensions
        cam_np = cam.squeeze().cpu().numpy()  # [H, W] = [8, 4]

        # Resize to match input spectrogram: [64, 32] (freq × time)
        cam_pil = Image.fromarray((cam_np * 255).astype(np.uint8))
        cam_resized = np.array(
            cam_pil.resize(
                (32, 64),  # (width, height) in PIL convention
                Image.BILINEAR,
            )
        )

        # Apply JET colormap for intuitive red-hot visualization
        colormap = cm.jet
        heatmap_rgba = colormap(cam_resized / 255.0)  # [64, 32, 4] RGBA
        heatmap_rgb = (heatmap_rgba[:, :, :3] * 255).astype(np.uint8)

        # Encode as base64 PNG for WebSocket transmission
        img = Image.fromarray(heatmap_rgb)
        buffer = io.BytesIO()
        img.save(buffer, format="PNG", optimize=True)
        buffer.seek(0)
        base64_str = base64.b64encode(buffer.getvalue()).decode("utf-8")

        return base64_str

    except Exception:
        # If Grad-CAM fails (e.g., device incompatibility on MPS),
        # return None rather than crashing the inference pipeline.
        # The verdict is still valid — explainability is best-effort.
        return None

    finally:
        # ─── Hook Cleanup ─────────────────────────────────────────
        # ALWAYS remove hooks to prevent memory leaks and interference
        # with subsequent forward passes.
        fwd_hook.remove()
        bwd_hook.remove()
