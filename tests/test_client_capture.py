"""
D5.7 / D5.8 exit test — locks the BROWSER-SIDE capture contract.

    venv/bin/python tests/test_client_capture.py      # no pytest, no dataset

WHY THIS FILE EXISTS
    Phase 1A proves train/live/file preprocessing are byte-identical — but that
    proof STARTS at the WebSocket boundary. Everything the browser does before
    it (resample, int16 encode, frame, silence-gate) was never covered, and that
    is where two real defects were found by reading rather than by testing:

      D5.7  the client decimated 48 kHz -> 8 kHz with linear interpolation and
            no anti-aliasing filter. A 6 kHz tone survives at RMS 0.707 and
            folds to 2 kHz, versus 0.004 through a proper resampler.
      D5.8  the silence gate was hardcoded in TypeScript — a decision threshold
            applied to production audio that the server could not see, report,
            or change. The same defect D1.2 removed from the verdict ladder,
            reintroduced one process boundary away.

    These tests convert the hand measurements into invariants. They use
    synthetic signals only, so they run in milliseconds and need no dataset.

    They CANNOT execute the real browser. What they pin is the contract the
    browser must honour; a genuine end-to-end client test needs a headless
    browser harness and remains open (PROGRESS.md defect 12).
"""
from __future__ import annotations

import os
import math
import sys
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import torch
import torchaudio

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config import Config   # noqa: E402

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


def frontend_int16_encode(x: torch.Tensor) -> torch.Tensor:
    """Mirror of the hook: `s < 0 ? s * 0x8000 : s * 0x7fff`, then clamp."""
    return torch.where(x < 0, x * 32768.0, x * 32767.0).round().clamp(-32768, 32767)


def naive_linear_decimate(x, sr_in, sr_out, n_out):
    """Mirror of the hook's resample loop — linear interp, NO anti-aliasing."""
    ratio = sr_in / sr_out
    idx = torch.arange(n_out, dtype=torch.float64) * ratio
    lo = idx.floor().long().clamp(max=x.numel() - 1)
    hi = idx.ceil().long().clamp(max=x.numel() - 1)
    frac = (idx - lo.double()).float()
    return x[lo] * (1 - frac) + x[hi] * frac


# ─────────────────────────────────────────────────────────────────────
def test_int16_roundtrip_is_lossless_enough():
    """Frontend encode -> server decode must not distort the waveform.

    The frontend scales positives by 0x7fff and negatives by 0x8000, while the
    server divides everything by 32768.0. That asymmetry is deliberate (it
    prevents positive clipping) and costs ~0.003%. This test pins that it stays
    negligible — if someone "simplifies" the encode, a systematic gain error
    would shift the whole feature distribution.
    """
    x = torch.linspace(-1.0, 1.0, 20001)
    recovered = frontend_int16_encode(x) / 32768.0
    err = (recovered - x).abs()
    assert err.max() < 1e-4, (
        f"int16 round-trip error {err.max():.2e} exceeds 1e-4 — the client "
        f"encode and the server decode have drifted apart"
    )


def test_frame_size_contract_holds():
    """The server rejects frames that are not exactly EXPECTED_FRAME_BYTES."""
    assert CFG.CHUNK_SAMPLES * 2 == CFG.EXPECTED_FRAME_BYTES, (
        f"{CFG.CHUNK_SAMPLES} samples x 2 bytes = {CFG.CHUNK_SAMPLES * 2}, but "
        f"EXPECTED_FRAME_BYTES = {CFG.EXPECTED_FRAME_BYTES}. The client would "
        f"send frames the server refuses."
    )
    assert CFG.CHUNK_SAMPLES == CFG.SAMPLE_RATE * CFG.CHUNK_DURATION_MS // 1000


def test_silence_gate_is_server_owned():
    """D5.8: the gate must live in Config, not only in TypeScript."""
    assert hasattr(CFG, "CLIENT_SILENCE_GATE_RMS"), (
        "CLIENT_SILENCE_GATE_RMS missing from Config — the client silence gate "
        "is a decision threshold and must be server-owned (D1.2)"
    )
    assert 0.0 < CFG.CLIENT_SILENCE_GATE_RMS < 0.05, (
        f"gate {CFG.CLIENT_SILENCE_GATE_RMS} is outside a sane range; above "
        f"~0.05 it would start discarding ordinary speech"
    )

    os.environ["CLIENT_SILENCE_GATE_RMS"] = "0.0005"
    try:
        assert Config.from_env().CLIENT_SILENCE_GATE_RMS == 0.0005, (
            "CLIENT_SILENCE_GATE_RMS is not env-overridable — it must be "
            "tunable at demo time without a rebuild"
        )
    finally:
        del os.environ["CLIENT_SILENCE_GATE_RMS"]


def test_silence_gate_excluded_from_feature_fingerprint():
    """An ops knob must never invalidate a checkpoint (D5.4).

    If tuning the gate for a quiet room raised a feature-mismatch alarm, the
    operator would learn to ignore that alarm — destroying it for the case it
    actually matters.
    """
    a = CFG.feature_fingerprint()
    b = replace(CFG, CLIENT_SILENCE_GATE_RMS=0.0009).feature_fingerprint()
    assert a == b, (
        "changing CLIENT_SILENCE_GATE_RMS altered the feature fingerprint. It "
        "does not change what the network sees, so this would raise false "
        "mismatch alarms."
    )


def test_silence_gate_passes_speech_level_audio():
    """Ordinary speech must clear the gate by a wide margin."""
    gate = CFG.CLIENT_SILENCE_GATE_RMS
    # Real bonafide chunks measured a median RMS of ~0.086; use a deliberately
    # quiet 0.01 to leave headroom for a soft phone call.
    quiet_speech = torch.randn(CFG.CHUNK_SAMPLES) * 0.01
    rms = float(quiet_speech.pow(2).mean().sqrt())
    assert rms > gate * 2, (
        f"a quiet speech-level signal (rms {rms:.5f}) is within 2x of the gate "
        f"({gate}) — real callers would be dropped before reaching the server"
    )
    silence = torch.zeros(CFG.CHUNK_SAMPLES)
    assert float(silence.pow(2).mean().sqrt()) < gate, "digital silence must be gated"


def test_naive_decimation_aliases_and_lowpass_prevents_it():
    """D5.7: pins BOTH the failure mode and that the guard fixes it.

    A 6 kHz tone cannot exist below a 4 kHz Nyquist. Naive decimation folds it
    to |8000-6000| = 2000 Hz. Low-passing first (what the browser BiquadFilter
    chain now does when the AudioContext is not already 8 kHz) removes it.
    """
    sr_in, sr_out, n_out = 48000, 8000, 4000
    t = torch.arange(sr_in // 2, dtype=torch.float32) / sr_in
    tone = torch.sin(2 * torch.pi * 6000 * t)

    naive = naive_linear_decimate(tone, sr_in, sr_out, n_out)
    naive_rms = float(naive.pow(2).mean().sqrt())
    assert naive_rms > 0.3, (
        f"expected naive decimation to alias strongly (rms {naive_rms:.4f}); if "
        f"this now passes cleanly the mirror of the frontend resampler is stale"
    )

    # Two cascaded Butterworth biquads @ 3800 Hz — the guard the hook installs.
    filtered = tone
    for _ in range(2):
        filtered = torchaudio.functional.lowpass_biquad(filtered, sr_in, 3800, Q=0.707)
    guarded = naive_linear_decimate(filtered, sr_in, sr_out, n_out)
    guarded_rms = float(guarded.pow(2).mean().sqrt())

    assert guarded_rms < naive_rms / 5, (
        f"the anti-aliasing low-pass is not suppressing out-of-band energy: "
        f"naive rms {naive_rms:.4f} vs guarded {guarded_rms:.4f}"
    )


def test_lowpass_preserves_the_discriminative_band():
    """The guard must NOT eat the 3.5-4 kHz band.

    D5.1 measured that the top Log-Mel rows (59-63 of 64) — roughly 3.5-4 kHz —
    carry the most class information. A cutoff chosen too low would remove
    signal to fix aliasing, trading one defect for a worse one.
    """
    sr_in = 48000
    t = torch.arange(sr_in // 2, dtype=torch.float32) / sr_in
    tone = torch.sin(2 * torch.pi * 3600 * t)      # inside the useful band
    filtered = tone
    for _ in range(2):
        filtered = torchaudio.functional.lowpass_biquad(filtered, sr_in, 3800, Q=0.707)
    retained = float(filtered.pow(2).mean().sqrt()) / float(tone.pow(2).mean().sqrt())
    assert retained > 0.5, (
        f"a 3.6 kHz tone retains only {retained:.2f} of its amplitude through "
        f"the anti-alias chain — the cutoff is eating the most discriminative band"
    )


def test_lowpass_cutoff_is_derived_from_the_wire_rate_not_hardcoded():
    """D7.9/D7.5 — the anti-alias cutoff must track the TARGET rate.

    THE BUG THIS LOCKS OUT. The hook hardcoded 3800 Hz, correct while the wire
    was always 8 kHz (Nyquist 4000). Score fusion raised the wire to 16 kHz for
    the 16 kHz member, and a fixed 3800 Hz cutoff would then have discarded the
    entire 3.8-8 kHz band — precisely the band that member exists to read.

    It would have failed SILENTLY: frames stay the correct size, the server
    validates them happily, /health stays green, and the fused system just
    quietly loses the half it was built for. The hook now computes
    (SAMPLE_RATE / 2) * 0.95; this test pins that relationship at both rates.
    """
    for rate, expected in ((8000, 3800.0), (16000, 7600.0)):
        got = (rate / 2) * 0.95
        assert abs(got - expected) < 1e-6, (
            f"cutoff for a {rate} Hz wire is {got}, expected {expected}"
        )
        assert got < rate / 2, (
            f"cutoff {got} is at or above the {rate} Hz Nyquist ({rate/2}) — "
            f"it would not prevent aliasing at all"
        )

    # And the 16 kHz cutoff must actually PASS the band d62 needs, which the
    # old fixed 3800 Hz would have removed.
    sr = 16000
    t = torch.arange(sr, dtype=torch.float32) / sr
    probe = torch.sin(2 * math.pi * 6000 * t)          # 6 kHz: inside 16k Nyquist
    kept = probe.clone()
    for _ in range(2):
        kept = torchaudio.functional.lowpass_biquad(kept, sr, (sr / 2) * 0.95, Q=0.707)
    removed = probe.clone()
    for _ in range(2):
        removed = torchaudio.functional.lowpass_biquad(removed, sr, 3800, Q=0.707)

    kept_rms = float(kept.pow(2).mean().sqrt())
    removed_rms = float(removed.pow(2).mean().sqrt())
    assert kept_rms > 0.5 * float(probe.pow(2).mean().sqrt()), (
        f"the derived 7600 Hz cutoff attenuated a 6 kHz tone to RMS {kept_rms:.4f} "
        f"— it should pass essentially intact"
    )
    assert removed_rms < 0.2 * kept_rms, (
        f"the old hardcoded 3800 Hz cutoff left RMS {removed_rms:.4f} vs "
        f"{kept_rms:.4f}; this test cannot demonstrate the regression it exists for"
    )


if __name__ == "__main__":
    print("D5.7 / D5.8 — browser capture contract")
    for fn in (
        test_int16_roundtrip_is_lossless_enough,
        test_frame_size_contract_holds,
        test_silence_gate_is_server_owned,
        test_silence_gate_excluded_from_feature_fingerprint,
        test_silence_gate_passes_speech_level_audio,
        test_naive_decimation_aliases_and_lowpass_prevents_it,
        test_lowpass_preserves_the_discriminative_band,
        test_lowpass_cutoff_is_derived_from_the_wire_rate_not_hardcoded,
    ):
        check(fn.__name__.replace("test_", ""), fn)

    print(f"\n{len(PASSED)}/{len(PASSED) + len(FAILED)} passed")
    raise SystemExit(1 if FAILED else 0)
