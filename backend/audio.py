"""
Detect-Synth — Canonical Audio Preprocessing (Single Source of Truth)

This module is the ONE place every audio transform lives. It exists to kill
*train/serve skew*: the model learns a decision boundary over the exact
distribution of numbers it was trained on, so the transform that produces
features MUST be byte-identical at training time and at both serving paths
(live WebSocket + file upload). Before this module, three call sites
(train.py, main.py live, main.py file) each hand-rolled a slightly different
chain — the model was trained on one distribution and served two others.

Design — two clearly-typed halves:

    preprocess_chunk()   DETERMINISTIC. Shared by train + live + file.
                         Same input chunk → same output, everywhere.
                         This is the transform that must never diverge.

    augment_chunk()      STOCHASTIC. TRAIN-ONLY regularization (packet
                         dropout, additive noise). Applying it at inference
                         would be a category error — it exists to make the
                         model robust, not to describe the real channel.

Contract:
    train:   load → resample → chunk → augment_chunk → preprocess_chunk → features
    serve:   (bytes|file) → resample → chunk → preprocess_chunk → features

Both pipelines end in the identical `preprocess_chunk → features` tail, so the
feature distribution the model sees is the same at train and serve time. The
only difference is the train-only augmentation prefix, which is exactly what
we want (train on degraded audio, generalize to clean).

Reference: DECISION.md D1.1 (canonical chain), FLOW.md §4 (preprocessing skew).
"""

from __future__ import annotations

import torch
import torchaudio.functional as F_audio

# ─── Deterministic-chain constants ───────────────────────────────────
# These describe the canonical telephony channel. They are deterministic
# and shared by train + serve. (Promoted to Config in Phase 1B if we want
# them env-overridable; kept as module constants here to keep 1A scoped to
# the skew fix.)
_MULAW_CHANNELS: int = 256          # G.711 μ-law: 256 levels = 8-bit
_TARGET_RMS: float = 0.1            # -20 dBFS target loudness
_SILENCE_RMS_FLOOR: float = 0.005   # below this = silence; don't amplify noise
_PRE_EMPHASIS_COEFF: float = 0.95   # standard telephony high-freq boost

# Bandpass is DEFAULT-OFF. At 8 kHz, Nyquist is already 4 kHz, so the
# downsample itself band-limits. A hard 300–3400 Hz bandpass would discard
# 3400–4000 Hz — exactly the high-frequency band where vocoder/synthesis
# artifacts concentrate. We keep the option (measured in Phase 4) but do NOT
# throw away detector evidence by default. See DECISION.md D1.1.
_BANDPASS_CENTRAL_FREQ: float = 1850.0
_BANDPASS_Q: float = 0.5

# ─── Train-only augmentation constants (stochastic) ──────────────────
_DROPOUT_MIN_MS: int = 10
_DROPOUT_MAX_MS: int = 50
_DROPOUT_MAX_COUNT: int = 3
_SNR_MIN_DB: float = 20.0
_SNR_MAX_DB: float = 40.0


# ═════════════════════════════════════════════════════════════════════
# Primitive transforms (each single-responsibility, testable in isolation)
# ═════════════════════════════════════════════════════════════════════


def fit_length(waveform: torch.Tensor, n_samples: int) -> torch.Tensor:
    """Pad (with zeros) or trim a 1-D waveform to exactly `n_samples`."""
    length = waveform.shape[-1]
    if length > n_samples:
        return waveform[..., :n_samples]
    if length < n_samples:
        return torch.nn.functional.pad(waveform, (0, n_samples - length))
    return waveform


def mu_law_pass(waveform: torch.Tensor) -> torch.Tensor:
    """
    G.711 μ-law codec round-trip: encode to 256 levels, decode back.

    Introduces the same 8-bit quantization noise a real PSTN/VoIP call
    imposes. Input is expected in [-1, 1].
    """
    encoded = F_audio.mu_law_encoding(waveform, _MULAW_CHANNELS)
    return F_audio.mu_law_decoding(encoded, _MULAW_CHANNELS)


def rms_normalize(
    waveform: torch.Tensor,
    target_rms: float = _TARGET_RMS,
    floor: float = _SILENCE_RMS_FLOOR,
) -> torch.Tensor:
    """
    Scale a waveform to a target RMS loudness (level-invariance).

    Telephony audio arrives at wildly varying amplitudes (carrier, handset,
    mic). Normalizing RMS removes absolute gain as a variable so the feature
    extractor sees a consistent scale. Silence (RMS < floor) is returned as
    zeros — we must not amplify a noise floor up to `target_rms`.
    """
    current_rms = torch.sqrt(torch.mean(waveform ** 2))
    if current_rms < floor:
        return torch.zeros_like(waveform)
    return waveform * (target_rms / current_rms)


def pre_emphasis(waveform: torch.Tensor, coeff: float = _PRE_EMPHASIS_COEFF) -> torch.Tensor:
    """
    First-order high-frequency emphasis:  y[t] = x[t] - coeff * x[t-1].

    Boosts the high-frequency band (+6 dB/octave) where vocoder phase
    signatures live. Information-preserving (a linear re-weighting, not a
    band cut), which is why it belongs in the deterministic chain.
    """
    if waveform.shape[-1] < 2:
        return waveform
    return torch.cat([waveform[..., :1], waveform[..., 1:] - coeff * waveform[..., :-1]], dim=-1)


def bandpass_telephony(waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
    """
    Optional ITU-T-style 300–3400 Hz telephony bandpass. DEFAULT-OFF (see
    module header): band-limiting discards the high-frequency detector
    evidence we depend on. Exposed for Phase 4 measurement, not default use.
    """
    return F_audio.bandpass_biquad(
        waveform,
        sample_rate=sample_rate,
        central_freq=_BANDPASS_CENTRAL_FREQ,
        Q=_BANDPASS_Q,
    )


# ═════════════════════════════════════════════════════════════════════
# The two public halves
# ═════════════════════════════════════════════════════════════════════


def preprocess_chunk(chunk: torch.Tensor, config) -> torch.Tensor:
    """
    DETERMINISTIC canonical preprocessing — SHARED by train + live + file.

    This is the transform whose output must be identical everywhere. Given
    one 8 kHz chunk it returns the exact tensor the feature engine consumes.

    Order (fixed):
        [bandpass?] → μ-law → rms_normalize → pre_emphasis → fit_length → clamp

      - μ-law before rms: μ-law needs input in [-1, 1] (raw audio is); rms
        may scale past 1, so it must come after.
      - clamp last: a shared, deterministic guard so every path produces the
        identical [-1, 1] range regardless of tiny post-rms overshoots.

    Args:
        chunk:  1-D (or [1, N]) float32 waveform at config.SAMPLE_RATE.
        config: Config (reads SAMPLE_RATE, CHUNK_SAMPLES, and the bandpass flag).

    Returns:
        1-D float32 tensor of length config.CHUNK_SAMPLES.
    """
    if chunk.dim() == 2:
        chunk = chunk.squeeze(0)

    apply_bandpass = getattr(config, "APPLY_BANDPASS", False)
    if apply_bandpass:
        chunk = bandpass_telephony(chunk, config.SAMPLE_RATE)

    chunk = mu_law_pass(chunk)
    chunk = rms_normalize(chunk)
    chunk = pre_emphasis(chunk)
    chunk = fit_length(chunk, config.CHUNK_SAMPLES)
    return torch.clamp(chunk, -1.0, 1.0)


def _apply_packet_dropout(waveform: torch.Tensor, sample_rate: int, generator=None) -> torch.Tensor:
    """Zero out 0–3 contiguous 10–50 ms slices (simulated packet loss)."""
    n_samples = waveform.shape[-1]
    n_drops = int(torch.randint(0, _DROPOUT_MAX_COUNT + 1, (1,), generator=generator).item())
    out = waveform.clone()
    lo = _DROPOUT_MIN_MS * sample_rate // 1000
    hi = _DROPOUT_MAX_MS * sample_rate // 1000 + 1
    for _ in range(n_drops):
        drop = int(torch.randint(lo, hi, (1,), generator=generator).item())
        if drop >= n_samples:
            continue
        start = int(torch.randint(0, n_samples - drop + 1, (1,), generator=generator).item())
        out[..., start : start + drop] = 0.0
    return out


def _apply_noise(waveform: torch.Tensor, generator=None) -> torch.Tensor:
    """Add white Gaussian noise at a random 20–40 dB SNR (scale-invariant)."""
    signal_power = torch.mean(waveform ** 2)
    if signal_power < 1e-8:
        return waveform  # silence — nothing to corrupt
    snr_db = torch.rand(1, generator=generator).item() * (_SNR_MAX_DB - _SNR_MIN_DB) + _SNR_MIN_DB
    snr_linear = 10 ** (snr_db / 10)
    noise_power = signal_power / snr_linear
    noise = torch.randn(waveform.shape, generator=generator) * torch.sqrt(noise_power)
    return waveform + noise


def augment_chunk(
    chunk: torch.Tensor,
    config,
    enable_dropout: bool = True,
    enable_noise: bool = True,
    generator=None,
) -> torch.Tensor:
    """
    STOCHASTIC train-only augmentation. Applied BEFORE preprocess_chunk.

    Contains only regularizers whose effect survives downstream rms
    normalization:
      - packet dropout (temporal gaps)
      - additive noise (SNR is scale-invariant, so it survives rms)

    Deliberately EXCLUDES:
      - μ-law  → lives in preprocess_chunk (deterministic, shared); doing it
                 here too would double-encode.
      - gain jitter → nullified by the downstream rms_normalize (rms erases
                 absolute scale), so it would be dead, misleading code.

    Args:
        chunk:          1-D float32 waveform at config.SAMPLE_RATE.
        config:         Config (reads SAMPLE_RATE).
        enable_dropout: toggle packet dropout.
        enable_noise:   toggle additive noise.
        generator:      optional torch.Generator for reproducible augmentation.
    """
    if chunk.dim() == 2:
        chunk = chunk.squeeze(0)
    if enable_dropout:
        chunk = _apply_packet_dropout(chunk, config.SAMPLE_RATE, generator=generator)
    if enable_noise:
        chunk = _apply_noise(chunk, generator=generator)
    return chunk
