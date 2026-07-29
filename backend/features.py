"""
Detect-Synth — Telephony Feature Fusion Engine

Dual-domain spectral feature extractor optimized for narrowband telephony
audio (8kHz, G.711 μ-law encoded). Extracts and fuses two complementary
spectral representations into a 2-channel spatial tensor for CNN-based
deepfake classification.

Pipeline:
    Raw Waveform [4000 samples @ 8kHz]
        │
        ├──► Branch A: Log-Mel Spectrogram [1, 64, 32]
        │    Captures perceptual auditory formant structure on a
        │    logarithmic frequency scale. Detects harmonic patterns
        │    and spectral envelope characteristics of human speech.
        │
        ├──► Branch B: LFCC Transform [1, 40, 32] → Interp → [1, 64, 32]
        │    Captures linear-frequency phase discontinuities and vocoder
        │    boundary artifacts. Critical for telephony where high-frequency
        │    cues (>4kHz) are physically absent after codec compression.
        │
        └──► Channel Concatenation → [2, 64, 32]
             Fused dual-domain "image" for EfficientNet-B0 CNN backbone.

Design Rationale:
    Single-domain representations (Mel-only or MFCC-only) lose critical
    discriminative information on narrowband 8kHz telephony audio. The
    dual-domain fusion provides the CNN with two orthogonal views of the
    same signal, enabling cross-domain spatial correlation learning.

    Log-Mel captures WHAT the signal sounds like (perceptual).
    LFCC captures HOW the signal was generated (linear phase artifacts).

Reference: docs/ARCHITECTURE.md §6 — Dual-Domain Feature Fusion Engine
Reference: DETECT-SYNTH.docx §2.1 — TORCHAUDIO FEATURE FUSION ENGINE
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.transforms as T

from backend.config import Config


class TelephonyFeatureFusionEngine(nn.Module):
    """
    Dual-domain spectral feature extractor for telephony-grade audio.

    Processes raw 1D waveform tensors and produces fused 2-channel
    spectral feature maps suitable for CNN classification. Both feature
    branches are computed in parallel, spatially aligned via bilinear
    interpolation, and concatenated along the channel axis.

    The output tensor [2, 64, 32] is analogous to a 2-channel "image"
    where:
        - Channel 0 = Log-Mel Spectrogram (perceptual domain)
        - Channel 1 = LFCC (linear domain)
        - Height (64) = frequency bins
        - Width (32) = time frames (500ms ÷ 16ms stride)

    This class extends nn.Module so that internal torchaudio transforms
    are properly registered as sub-modules and respect .to(device) calls.

    Args:
        config: Configuration object with spectral extraction parameters.
                If None, uses default Config().

    Example:
        >>> from backend.config import Config
        >>> config = Config()
        >>> engine = TelephonyFeatureFusionEngine(config).to(config.DEVICE)
        >>> waveform = torch.randn(4000, device=config.DEVICE)
        >>> features = engine(waveform)
        >>> features.shape
        torch.Size([2, 64, 32])
    """

    def __init__(self, config: Config | None = None) -> None:
        super().__init__()

        self.config = config or Config()

        # ─── Branch A: Log-Mel Spectrogram Transform ───────────────
        #
        # MelSpectrogram(center=True) zero-pads the signal symmetrically
        # before STFT, producing exactly:
        #   n_frames = floor(n_samples / hop_length) + 1
        #            = floor(4000 / 128) + 1
        #            = 31 + 1 = 32
        #
        # Output shape: [1, n_mels, n_frames] = [1, 64, 32]
        #
        self.mel_transform = T.MelSpectrogram(
            sample_rate=self.config.SAMPLE_RATE,
            n_fft=self.config.N_FFT,
            hop_length=self.config.HOP_LENGTH,
            n_mels=self.config.N_MELS,
            center=True,        # Symmetric padding for exact frame count
            power=2.0,          # Power spectrogram (magnitude²)
            norm="slaney",      # Slaney-style Mel normalization
            mel_scale="slaney", # Consistent with librosa defaults
        )

        # ─── Branch B: LFCC Transform ─────────────────────────────
        #
        # Linear Frequency Cepstral Coefficients computed via a linear
        # (non-Mel) filter bank. Preserves linear phase information
        # that Mel warping discards — critical for detecting vocoder
        # phase discontinuities in synthetic speech.
        #
        # Raw output shape: [1, n_lfcc, n_frames] = [1, 40, 32]
        # After interpolation: [1, 64, 32] (spatially aligned with Mel)
        #
        self.lfcc_transform = T.LFCC(
            sample_rate=self.config.SAMPLE_RATE,
            n_lfcc=self.config.N_LFCC,
            speckwargs={
                "n_fft": self.config.N_FFT,
                "hop_length": self.config.HOP_LENGTH,
                "center": True,
            },
        )

        # ─── Target Spatial Dimensions ────────────────────────────
        self._target_freq: int = self.config.FEATURE_FREQ_BINS    # 64
        self._target_time: int = self.config.FEATURE_TIME_FRAMES  # 32

        # ─── Numerical Stability Constant ─────────────────────────
        # Prevents log(0) → -inf in Log-Mel computation
        self._log_eps: float = 1e-8

    def _extract_log_mel(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Extract Log-Mel Spectrogram from a mono waveform.

        Applies the Mel filter bank via STFT, then takes the natural
        logarithm for dynamic range compression (matching human auditory
        perception of loudness).

        Args:
            waveform: Audio tensor of shape [1, num_samples].

        Returns:
            Log-Mel spectrogram of shape [1, 64, T] where T depends
            on input length (T=32 for 4000 samples with hop_length=128).
        """
        # MelSpectrogram: [1, N] → [1, n_mels, T]
        mel_power = self.mel_transform(waveform)

        # Log compression: log(x + ε) for numerical stability
        # This compresses the dynamic range from ~10⁶ to ~14,
        # making quiet formant details visible alongside loud harmonics.
        log_mel = torch.log(mel_power + self._log_eps)

        return log_mel

    def _extract_lfcc(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Extract LFCC features and spatially align to Mel dimensions.

        The raw LFCC output has n_lfcc=40 frequency bins, which differs
        from the Mel output (n_mels=64). Bilinear interpolation resizes
        the LFCC representation to [1, 64, 32] for channel-wise fusion.

        Why bilinear interpolation (not zero-padding or truncation)?
            - Zero-padding introduces artificial high-frequency edges
            - Truncation loses information
            - Bilinear interpolation smoothly distributes existing
              information across the target grid without artifacts

        Args:
            waveform: Audio tensor of shape [1, num_samples].

        Returns:
            Interpolated LFCC tensor of shape [1, 64, 32].
        """
        # LFCC: [1, N] → [1, n_lfcc, T] = [1, 40, T]
        lfcc_raw = self.lfcc_transform(waveform)

        # F.interpolate requires 4D input for bilinear mode:
        # [batch, channels, height, width]
        lfcc_4d = lfcc_raw.unsqueeze(0)  # [1, 1, 40, T]

        lfcc_aligned = F.interpolate(
            lfcc_4d,
            size=(self._target_freq, self._target_time),
            mode="bilinear",
            align_corners=False,
        )

        # Remove the synthetic batch dimension: [1, 1, 64, 32] → [1, 64, 32]
        return lfcc_aligned.squeeze(0)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Extract and fuse dual-domain features from a raw audio waveform.

        This is the main entry point called during both training and
        inference. The full pipeline:

            1. Normalize input shape to [1, N] (add channel dim if needed)
            2. Branch A: Log-Mel Spectrogram → [1, 64, 32]
            3. Branch B: LFCC → interpolate → [1, 64, 32]
            4. Channel concatenation → [2, 64, 32]

        Both branches share the same time-frequency grid after alignment,
        enabling the downstream CNN to learn cross-domain correlations
        (e.g., "Mel formant present but LFCC phase is discontinuous"
        → likely vocoder artifact → synthetic).

        Args:
            waveform: Raw audio tensor.
                Shape: [num_samples] or [1, num_samples]
                Dtype: float32
                Range: [-1.0, 1.0] (normalized by dividing int16 by 32768)

        Returns:
            Fused dual-domain feature tensor of shape [2, 64, 32].

        Raises:
            ValueError: If input tensor has unexpected shape or dimensions.
        """
        # ─── Step 1: Input Shape Normalization ─────────────────────
        if waveform.dim() == 1:
            # Bare waveform [N] → add channel dimension [1, N]
            waveform = waveform.unsqueeze(0)
        elif waveform.dim() == 2:
            if waveform.shape[0] != 1:
                raise ValueError(
                    f"Expected mono waveform with shape [1, num_samples], "
                    f"got shape {list(waveform.shape)}. Multi-channel audio "
                    f"is not supported — Detect-Synth operates on mono telephony."
                )
        else:
            raise ValueError(
                f"Expected 1D [num_samples] or 2D [1, num_samples] tensor, "
                f"got {waveform.dim()}D tensor with shape {list(waveform.shape)}."
            )

        # ─── Step 2: Branch A — Perceptual Domain (Log-Mel) ───────
        log_mel = self._extract_log_mel(waveform)  # [1, 64, T]

        # Interpolation guard: ensure exact target dimensions even if
        # input length varies slightly (e.g., 3900 samples instead of 4000
        # due to network jitter or partial frame at stream boundaries).
        if log_mel.shape[1] != self._target_freq or log_mel.shape[2] != self._target_time:
            log_mel = F.interpolate(
                log_mel.unsqueeze(0),  # [1, 1, freq, time]
                size=(self._target_freq, self._target_time),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)  # [1, 64, 32]

        # ─── Step 3: Branch B — Linear Domain (LFCC) ──────────────
        lfcc = self._extract_lfcc(waveform)  # [1, 64, 32] (already interpolated)

        # ─── Step 4: Channel Fusion ────────────────────────────────
        # Concatenate along dim=0 (channel axis):
        #   [1, 64, 32] + [1, 64, 32] → [2, 64, 32]
        #
        # The resulting tensor is analogous to a 2-channel image where
        # the CNN backbone learns spatial correlations between the
        # perceptual (Mel) and linear (LFCC) spectral views.
        fused = torch.cat([log_mel, lfcc], dim=0)  # [2, 64, 32]

        return fused
