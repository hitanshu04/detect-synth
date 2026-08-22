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

# ─── Convolutive channel-coloration constants (stochastic, train-only) ─
# DEFAULT-OFF at the code level (max_filters=0) so any caller without the
# Config knobs keeps the original behavior. The trainer's Config turns these
# ON (see DECISION.md D4.2). Rationale: the eval diagnosis showed the model
# had MEMORIZED the spectral fingerprints of the 6 training attacks (A01–A06)
# and so scored two unseen attacks (A07/A10) BELOW real voice. Randomly
# re-coloring the spectrum every sample — a handful of random peaking-EQ
# biquads — denies the model any fixed spectral shortcut, forcing it to key on
# artifacts that survive an arbitrary channel. This is the RawBoost "linear
# convolutive noise" idea, done with cheap CPU biquads and NO external data.
_COLOR_MAX_FILTERS_DEFAULT: int = 0      # 0 = off (safe fallback)
_COLOR_FREQ_MIN_HZ: float = 150.0
_COLOR_FREQ_MAX_HZ: float = 3800.0       # < Nyquist(4k); telephony band
_COLOR_GAIN_MAX_DB: float = 12.0         # random gain ∈ [-12, +12] dB per filter
_COLOR_Q_MIN: float = 0.5
_COLOR_Q_MAX: float = 2.0

# ── Room reverb (acoustic coupling), train-only — DECISION.md D6.4 ──
# RT60 range spans a small quiet office (~0.15 s) to a live meeting room
# (~0.60 s), which brackets where a laptop demo actually happens. DRR spans a
# close mic (+15 dB, mostly direct sound) to a phone propped a metre away
# (0 dB, equal direct and reverberant energy) — the actual demo geometry.
_REVERB_RT60_MIN_S: float = 0.15
_REVERB_RT60_MAX_S: float = 0.60
_REVERB_DRR_MIN_DB: float = 0.0
_REVERB_DRR_MAX_DB: float = 15.0
_REVERB_PROB_DEFAULT: float = 0.0    # 0 = OFF; opt-in, like every other lever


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


def preprocess_window(waveform: torch.Tensor, config) -> torch.Tensor:
    """
    Preprocess a MULTI-CHUNK context window (DECISION.md D6.1).

    The model may look at more audio than one streaming frame:
    CHUNK_DURATION_MS (500) is how often a verdict is emitted, MODEL_WINDOW_MS
    is how much audio each verdict is based on. This builds the latter from the
    former.

    CRITICAL DESIGN CHOICE — chunk-wise, not whole-window.
        Each CHUNK_SAMPLES slice goes through `preprocess_chunk` INDEPENDENTLY
        and the results are concatenated. The alternative (RMS-normalising the
        whole window at once) would make a sample's processed value depend on
        audio up to 4 s away, which the live path cannot reproduce: it receives
        500 ms at a time and must commit to each frame as it arrives.
        Chunk-wise keeps train, live and file byte-identical — the Phase-1A
        guarantee — and leaves `preprocess_chunk` itself completely unchanged.

        It also preserves per-chunk loudness normalisation, so a quiet passage
        inside a loud call is not scaled down into the noise floor.

    Args:
        waveform: 1-D float32 at config.SAMPLE_RATE, any length.
        config:   Config (reads CHUNK_SAMPLES, MODEL_WINDOW_SAMPLES).

    Returns:
        1-D float32 of exactly config.MODEL_WINDOW_SAMPLES, left-padded with
        silence if the input is shorter (a call that just started has no history).
    """
    if waveform.dim() == 2:
        waveform = waveform.squeeze(0)

    n_chunk = config.CHUNK_SAMPLES
    n_window = getattr(config, "MODEL_WINDOW_SAMPLES", n_chunk)

    # ── Short input: REPEAT-pad, never zero-pad (DECISION.md D6.1) ──
    # Zero-padding a short utterance is a label shortcut, not a neutral filler.
    # Measured on the train split at a 4 s window: 78.9% of bonafide but only
    # 70.4% of spoof utterances are shorter than the window, so "how much
    # silence was appended" correlates with the label. A model will happily
    # learn that instead of synthesis artifacts — it trains fast and collapses
    # on anything scored differently. (A 4 s zero-padded smoke run produced
    # 82% EER: worse than chance, with training loss falling cleanly.)
    #
    # Tiling the signal to fill the window is the standard ASVspoof remedy: it
    # removes the shortcut, keeps every frame real audio, and — critically —
    # is identical on both sides, because the live path tiles its partial
    # buffer the same way at the start of a call.
    n = waveform.shape[-1]
    if n == 0:
        return torch.zeros(n_window, dtype=waveform.dtype)
    if n < n_window:
        reps = -(-n_window // n)                      # ceil division
        waveform = waveform.repeat(reps)[:n_window]
    else:
        waveform = waveform[-n_window:]               # newest audio

    pieces = [
        preprocess_chunk(waveform[s:s + n_chunk], config)
        for s in range(0, n_window, n_chunk)
    ]
    return torch.cat(pieces)[:n_window]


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


def _apply_noise(
    waveform: torch.Tensor,
    snr_min_db: float = _SNR_MIN_DB,
    snr_max_db: float = _SNR_MAX_DB,
    generator=None,
) -> torch.Tensor:
    """Add white Gaussian noise at a random SNR in [snr_min_db, snr_max_db] dB."""
    signal_power = torch.mean(waveform ** 2)
    if signal_power < 1e-8:
        return waveform  # silence — nothing to corrupt
    snr_db = torch.rand(1, generator=generator).item() * (snr_max_db - snr_min_db) + snr_min_db
    snr_linear = 10 ** (snr_db / 10)
    noise_power = signal_power / snr_linear
    noise = torch.randn(waveform.shape, generator=generator) * torch.sqrt(noise_power)
    return waveform + noise


def _apply_convolutive_coloration(
    waveform: torch.Tensor,
    sample_rate: int,
    max_filters: int,
    freq_min: float = _COLOR_FREQ_MIN_HZ,
    freq_max: float = _COLOR_FREQ_MAX_HZ,
    gain_max_db: float = _COLOR_GAIN_MAX_DB,
    q_min: float = _COLOR_Q_MIN,
    q_max: float = _COLOR_Q_MAX,
    generator=None,
) -> torch.Tensor:
    """
    Randomly re-color the spectrum with 1..max_filters peaking-EQ biquads.

    Each biquad boosts/cuts a random frequency by a random gain — stacking a
    few produces an arbitrary smooth channel/device transfer function. This is
    the core generalization lever (DECISION.md D4.2): it removes any fixed
    spectral fingerprint the model could memorize, so it must learn synthesis
    artifacts that survive an unknown channel (the unseen-attack condition).

    Peak-normalizes if the filtered signal exceeds [-1, 1] so the downstream
    μ-law codec still receives a valid-range input (rms_normalize erases the
    absolute gain afterwards anyway, so this is loss-free).
    """
    if max_filters < 1:
        return waveform
    n_filters = int(torch.randint(1, max_filters + 1, (1,), generator=generator).item())
    out = waveform
    nyquist = sample_rate / 2.0
    hi = min(freq_max, 0.95 * nyquist)  # keep center strictly below Nyquist
    for _ in range(n_filters):
        u = torch.rand(3, generator=generator)
        center = float(freq_min + u[0].item() * (hi - freq_min))
        gain_db = float((u[1].item() * 2.0 - 1.0) * gain_max_db)   # [-gain, +gain]
        q = float(q_min + u[2].item() * (q_max - q_min))
        out = F_audio.equalizer_biquad(out, sample_rate, center, gain_db, q)
    peak = out.abs().max()
    if peak > 1.0:
        out = out / peak
    return out


def _apply_room_reverb(
    waveform: torch.Tensor,
    sample_rate: int,
    rt60_min_s: float = _REVERB_RT60_MIN_S,
    rt60_max_s: float = _REVERB_RT60_MAX_S,
    drr_min_db: float = _REVERB_DRR_MIN_DB,
    drr_max_db: float = _REVERB_DRR_MAX_DB,
    generator=None,
) -> torch.Tensor:
    """Convolve with a synthetic room impulse response (DECISION.md D6.4).

    WHY THIS EXISTS — the measured demo failure.
        The live demo plays a call through a phone speaker, across a room, into
        a laptop mic. The model has only ever seen clean studio audio. Measured
        on ASVspoof PA (real speech recorded through real speaker+room+mic
        chains, 27 acoustic environments), that domain shift makes REAL HUMANS
        get wrongly flagged far more often:

            clean studio        coupled through a room
            SUSPICIOUS   1.7%           21.7%
            SYNTHETIC    0.0%           10.8%

        A 13x rise in false alarms on genuine callers. This is a bigger threat
        to the demo than the EER number, because it fires on the presenter.

    METHOD — exponentially-decaying noise RIR.
        A room impulse response is, to first order, a direct impulse followed by
        a dense tail of reflections decaying exponentially at a rate set by
        RT60 (the time to decay 60 dB). Gaussian noise shaped by exp(-6.91t/RT60)
        reproduces that late-field statistic well, which is what matters here:
        we need the model to become invariant to reverberant smearing, not to
        model one specific room's early reflections.

        DRR (direct-to-reverberant ratio) controls how far the "microphone"
        sits from the source — low DRR = distant mic = more reverberant. Both
        RT60 and DRR are randomised per utterance so no single room can be
        memorised, the same principle that made D4.2's channel coloration work.

    Deliberately synthetic rather than measured RIRs: ASVspoof PA ships
    recordings, not impulse responses, and PA is reserved as the HELD-OUT test
    of whether this simulation is realistic. Training on simulated coupling and
    validating on real coupled audio is the only way to know the simulation
    generalises rather than merely matching itself.
    """
    n = waveform.shape[-1]
    if n < 2:
        return waveform

    u = torch.rand(2, generator=generator)
    rt60 = float(rt60_min_s + u[0].item() * (rt60_max_s - rt60_min_s))
    drr_db = float(drr_min_db + u[1].item() * (drr_max_db - drr_min_db))

    # RIR length: 1.5x RT60 captures the audible tail without wasting compute.
    ir_len = max(8, min(int(1.5 * rt60 * sample_rate), n))
    t = torch.arange(ir_len, dtype=torch.float32) / sample_rate
    decay = torch.exp(-6.91 * t / rt60)                 # -60 dB at t = RT60
    tail = torch.randn(ir_len, generator=generator) * decay

    # Direct path at index 0, scaled so direct/reverberant matches the target.
    tail_energy = float(tail.pow(2).sum()) + 1e-12
    direct_gain = float((10.0 ** (drr_db / 10.0)) * tail_energy) ** 0.5
    rir = tail.clone()
    rir[0] += direct_gain
    rir = rir / (rir.abs().max() + 1e-12)

    # 'full' convolution then trim to the original length, keeping alignment:
    # the direct path sits at index 0, so the head of the result is the signal.
    wet = torch.nn.functional.conv1d(
        waveform.view(1, 1, -1),
        rir.flip(0).view(1, 1, -1),
        padding=ir_len - 1,
    ).view(-1)[:n]

    peak = wet.abs().max()
    if peak > 1.0:                     # keep the downstream mu-law input valid
        wet = wet / peak
    return wet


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
      - convolutive coloration (random channel/device transfer function)
      - packet dropout (temporal gaps)
      - additive noise (SNR is scale-invariant, so it survives rms)

    Order = channel → packet loss → line noise (the physical signal chain).
    Strength is Config-driven (D4.2); the getattr fallbacks reproduce the
    original gentle behavior for any caller/test without those knobs:
      - AUG_COLOR_MAX_FILTERS (default 0 = coloration OFF)
      - AUG_SNR_MIN_DB / AUG_SNR_MAX_DB (default 20/40)

    Deliberately EXCLUDES:
      - μ-law  → lives in preprocess_chunk (deterministic, shared); doing it
                 here too would double-encode.
      - gain jitter → nullified by the downstream rms_normalize (rms erases
                 absolute scale), so it would be dead, misleading code.

    Args:
        chunk:          1-D float32 waveform at config.SAMPLE_RATE.
        config:         Config (reads SAMPLE_RATE + AUG_* knobs).
        enable_dropout: toggle packet dropout.
        enable_noise:   toggle additive noise + coloration.
        generator:      optional torch.Generator for reproducible augmentation.
    """
    if chunk.dim() == 2:
        chunk = chunk.squeeze(0)

    color_max_filters = int(getattr(config, "AUG_COLOR_MAX_FILTERS",
                                    _COLOR_MAX_FILTERS_DEFAULT))
    snr_min = float(getattr(config, "AUG_SNR_MIN_DB", _SNR_MIN_DB))
    snr_max = float(getattr(config, "AUG_SNR_MAX_DB", _SNR_MAX_DB))
    reverb_prob = float(getattr(config, "AUG_REVERB_PROB", _REVERB_PROB_DEFAULT))

    # ── ROOM first: the physical signal chain is
    #    source → ROOM → microphone/device → transmission → line noise.
    # Reverb must precede coloration because a room acts on the sound before
    # any device colours it; applying them in the wrong order would model a
    # microphone's response being reverberated, which is not a thing.
    # Applied probabilistically (not every sample) so the model still sees
    # clean, close-mic'd audio too — a detector that ONLY works reverberated
    # would trade one domain gap for another. See DECISION.md D6.4.
    if (enable_noise and reverb_prob > 0.0
            and float(torch.rand(1, generator=generator).item()) < reverb_prob):
        chunk = _apply_room_reverb(chunk, config.SAMPLE_RATE, generator=generator)

    # Channel: random spectral coloration (the unseen-attack lever, D4.2).
    if enable_noise and color_max_filters >= 1:
        chunk = _apply_convolutive_coloration(
            chunk, config.SAMPLE_RATE, color_max_filters, generator=generator
        )
    if enable_dropout:
        chunk = _apply_packet_dropout(chunk, config.SAMPLE_RATE, generator=generator)
    if enable_noise:
        chunk = _apply_noise(chunk, snr_min, snr_max, generator=generator)
    return chunk
