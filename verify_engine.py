"""
Serving-path verification — does the trained model actually work THROUGH THE
PRODUCT, not just through the offline evaluator?

WHY THIS EXISTS
    `evaluate.py` calls score_utterances() -> MEAN over every 500 ms window of a
    file. The live product calls process_chunk_sync() -> ONE 500 ms chunk, VAD-
    gated, then a median-of-3 smoother and a threshold ladder. Those are
    different estimators over different amounts of evidence, and only the first
    was ever measured.

    Measured gap (d42, 800 dev calls): utterance-level 17.00% EER vs chunk-level
    22.73%. The product operates ~5.7 EER points worse than its own evaluator,
    by construction. That number does not appear anywhere else.

    This script drives the REAL process_chunk_sync() with a real ServerState and
    the real Silero VAD, so nothing here is a reimplementation that could drift.

WHAT IT REPORTS
    chunk-level EER      what a single live decision is worth
    utterance-level EER  cross-check against the evaluate.py headline
    VAD pass rate        speech wrongly gated out is silent accuracy loss
    score distributions  per class, to see separation directly
    verdict outcomes     what the shipped ladder actually decides, per call
    degenerate inputs    silence / noise / DC / tone must never read as a threat

READ-ONLY. Never trains, never writes weights.

    venv/bin/python verify_engine.py --weights weights/detect_synth.d42.pth --n 400
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import numpy as np
import torch
import torchaudio

sys.path.insert(0, str(Path(__file__).resolve().parent))

from backend import main as M                              # noqa: E402
from backend.config import Config                          # noqa: E402
from backend.features import TelephonyFeatureFusionEngine   # noqa: E402
from backend.train import compute_eer                       # noqa: E402

DEV_PROTOCOL = "ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt"
DEV_FLAC = "ASVspoof2019_LA_dev/flac"

VERDICT_RANK = {"GENUINE": 0, "SUSPICIOUS": 1, "SYNTHETIC": 2, "EMERGENCY": 3}


# ─────────────────────────────────────────────────────────────────────
# Shared helpers — imported by calibrate_thresholds.py
# ─────────────────────────────────────────────────────────────────────
def build_state(weights: str, disable_gradcam: bool = True,
                legacy_features: bool = False,
                fusion: bool = False) -> "M.ServerState":
    """Construct the real ServerState the server uses, pointed at `weights`.

    disable_gradcam raises the Grad-CAM threshold out of reach. It changes only
    speed, never the score, so measurements stay faithful.

    legacy_features disables D5.1 per-channel normalization. REQUIRED for any
    checkpoint trained before D5.1 (d41, d42, and everything earlier). Those
    models learned on raw-scale features; feeding them normalized inputs
    collapses their score distribution — measured on d42, bonafide and spoof
    medians land within 0.001 of each other and chunk EER goes to ~55%, i.e.
    worse than chance. A checkpoint and a feature configuration are a matched
    pair, not independent choices.
    """
    cfg = Config()
    overrides = {"MODEL_CHECKPOINT_PATH": weights}

    # ── Adopt the checkpoint's own feature geometry (D6.3) ──────────────
    # Config() defaults describe ONE geometry (8 kHz / 64 mel). A checkpoint
    # trained with any other — d62 is 16 kHz / 128 mel — cannot even be loaded
    # against those defaults: `size mismatch [128, 3584] vs [128, 1024]`.
    # The D5.4 sidecar already records exactly what is needed, so read it and
    # adapt. Explicit flags below still win, so --legacy-features can override.
    meta_path = Path(weights + ".meta.json")
    if meta_path.exists():
        try:
            fc = json.loads(meta_path.read_text()).get("feature_config", {})
            for key, cfg_key in (
                ("sample_rate", "SAMPLE_RATE"), ("n_fft", "N_FFT"),
                ("hop_length", "HOP_LENGTH"), ("n_mels", "N_MELS"),
                ("n_lfcc", "N_LFCC"), ("apply_bandpass", "APPLY_BANDPASS"),
                ("apply_feature_norm", "APPLY_FEATURE_NORM"),
            ):
                if key in fc:
                    overrides[cfg_key] = fc[key]
            if "n_mels" in fc:            # height must track n_mels
                overrides["FEATURE_FREQ_BINS"] = fc["n_mels"]
        except Exception as exc:
            print(f"  WARNING: unreadable sidecar ({exc}); using Config() defaults.",
                  file=sys.stderr)

    if disable_gradcam:
        overrides["GRADCAM_THRESHOLD"] = 2.0
    if legacy_features:
        # Explicit flag beats the sidecar — needed for pre-D5.4 checkpoints
        # that have no sidecar, or to deliberately score on the legacy chain.
        overrides["APPLY_FEATURE_NORM"] = False
    cfg = replace(cfg, **overrides)

    # ── Score fusion (D7.5) ────────────────────────────────────────────
    # Built HERE rather than in each tool so verify_engine and
    # calibrate_thresholds measure the exact topology the server runs. A
    # calibrator that scored a different system than production would produce
    # thresholds that are precisely wrong.
    #
    # The wire must carry the highest rate any member needs, and `cfg` above is
    # the SINGLE-model config (8 kHz for d42). Fusion members resample down for
    # themselves, so the wire is raised here to the ensemble's requirement —
    # otherwise the 16 kHz member is fed upsampled 8 kHz audio and runs
    # degraded by a measured 2.8 EER points.
    fusion_engine = None
    if fusion:
        from backend.fusion import FusionEngine

        fusion_engine = FusionEngine(
            cfg.FUSION_CHECKPOINTS, cfg.FUSION_WEIGHTS,
            cfg.FUSION_NORM_MEAN, cfg.FUSION_NORM_STD, torch.device(cfg.DEVICE),
        )
        cfg = replace(
            cfg,
            SAMPLE_RATE=fusion_engine.required_wire_rate,
            WIRE_SAMPLE_RATE=fusion_engine.required_wire_rate,
        )
        print(f"  fusion: {len(fusion_engine.members)} members, "
              f"wire {cfg.SAMPLE_RATE} Hz")

    model = M.load_model(cfg)
    engine = TelephonyFeatureFusionEngine(cfg)
    try:
        vad = M.load_vad_model()
    except Exception:
        vad = None

    try:
        return M.ServerState(
            config=cfg, device=torch.device(cfg.DEVICE), model=model,
            feature_engine=engine, vad_model=vad, active_connections=0,
            fusion=fusion_engine,
        )
    except TypeError:                       # not a dataclass — build manually
        st = object.__new__(M.ServerState)
        st.config, st.device = cfg, torch.device(cfg.DEVICE)
        st.model, st.feature_engine = model, engine
        st.vad_model, st.active_connections = vad, 0
        st.fusion = fusion_engine
        return st


def load_utterance(path: Path, sample_rate: int) -> torch.Tensor:
    wav, sr = torchaudio.load(str(path))
    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)
    if sr != sample_rate:
        wav = torchaudio.functional.resample(wav, sr, sample_rate)
    return wav.squeeze(0)


def to_pcm16(x: torch.Tensor) -> bytes:
    """Match exactly what the browser sends: int16 little-endian mono PCM."""
    return (x.clamp(-1, 1) * 32767.0).to(torch.int16).numpy().tobytes()


def sample_protocol(data_dir: Path, n_per_class: int, seed: int = 42):
    bona, spoof = [], []
    for line in (data_dir / DEV_PROTOCOL).read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        (bona if parts[4] == "bonafide" else spoof).append(parts[1])
    rng = random.Random(seed)
    rng.shuffle(bona)
    rng.shuffle(spoof)
    return bona[:n_per_class], spoof[:n_per_class]


def score_calls(state, data_dir: Path, n_per_class: int, seed: int = 42,
                progress: bool = True):
    """Drive the REAL serving path over dev calls.

    Returns (labels, calls) where calls[i] is the ordered per-chunk sequence of
    (raw_score, is_speech, verdict) for one simulated call. A fresh SessionState
    per utterance means the smoother and threat counter start clean, exactly as
    they would for a new caller.
    """
    cfg = state.config
    bona, spoof = sample_protocol(data_dir, n_per_class, seed)
    labels, calls, skipped = [], [], 0

    for label, ids in ((0, bona), (1, spoof)):
        for i, uid in enumerate(ids):
            path = data_dir / DEV_FLAC / f"{uid}.flac"
            if not path.exists():
                skipped += 1
                continue
            wav = load_utterance(path, cfg.SAMPLE_RATE)
            n = cfg.CHUNK_SAMPLES
            if wav.numel() < n:
                skipped += 1
                continue

            session = M.SessionState()
            seq = []
            for s in range(0, wav.numel() - n + 1, n):
                r = M.process_chunk_sync(to_pcm16(wav[s:s + n]), session, state)
                seq.append((
                    r["classification"]["raw_score"],
                    bool(r["vad"]["is_speech"]),
                    r["classification"]["verdict"],
                ))
            labels.append(label)
            calls.append(seq)
            if progress and (i + 1) % 100 == 0:
                print(f"    {'bonafide' if label == 0 else 'spoof   '} "
                      f"{i + 1}/{len(ids)}", file=sys.stderr)

    return np.array(labels), calls, skipped


# ─────────────────────────────────────────────────────────────────────
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data-dir", default="/Users/apple/Downloads/archive/LA/LA")
    ap.add_argument("--n", type=int, default=400, help="utterances per class")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results/engine_verification.json")
    ap.add_argument("--legacy-features", action="store_true",
                    help="disable D5.1 normalization — REQUIRED for pre-D5.1 "
                         "checkpoints (d41, d42 and earlier)")
    ap.add_argument("--fusion", action="store_true",
                    help="Score through the D7.5 two-model ensemble instead of "
                         "a single checkpoint. Measured 24.90%% -> 20.26%% eval "
                         "EER. Raises the wire rate to the highest member rate "
                         "so the 16 kHz member is not fed upsampled 8 kHz audio.")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    print("=" * 70)
    print("ENGINE VERIFICATION — real serving path (process_chunk_sync)")
    print("=" * 70)

    state = build_state(args.weights, legacy_features=args.legacy_features,
                           fusion=args.fusion)
    cfg = state.config
    print(f"  weights : {args.weights}")
    print(f"  device  : {cfg.DEVICE}   vad: "
          f"{'silero' if state.vad_model is not None else 'ENERGY FALLBACK'}")
    print(f"  feature norm: {'ON' if cfg.APPLY_FEATURE_NORM else 'OFF'}\n")

    t0 = time.perf_counter()
    labels, calls, skipped = score_calls(state, data_dir, args.n, args.seed)
    elapsed = time.perf_counter() - t0

    chunk_scores, chunk_labels = [], []
    utt_scores, utt_labels = [], []
    verdicts, vad_pass, vad_total = Counter(), 0, 0
    worst_per_call = []

    for label, seq in zip(labels, calls):
        speech = []
        worst = 0
        for raw, is_speech, verdict in seq:
            vad_total += 1
            if is_speech:
                vad_pass += 1
                speech.append(raw)
                chunk_scores.append(raw)
                chunk_labels.append(label)
            verdicts[verdict] += 1
            worst = max(worst, VERDICT_RANK[verdict])
        if speech:
            utt_scores.append(float(np.mean(speech)))
            utt_labels.append(label)
        worst_per_call.append((label, worst))

    ch_eer, ch_thr = compute_eer(np.array(chunk_labels), np.array(chunk_scores))
    ut_eer, ut_thr = compute_eer(np.array(utt_labels), np.array(utt_scores))

    cs, cl = np.array(chunk_scores), np.array(chunk_labels)
    dist = {
        name: {
            "n": int((cl == i).sum()),
            "p05": round(float(np.percentile(cs[cl == i], 5)), 4),
            "p50": round(float(np.percentile(cs[cl == i], 50)), 4),
            "mean": round(float(cs[cl == i].mean()), 4),
            "p95": round(float(np.percentile(cs[cl == i], 95)), 4),
        }
        for i, name in ((0, "bonafide"), (1, "spoof"))
    }

    n_bona = int((labels == 0).sum())
    n_spoof = int((labels == 1).sum())
    far_any = sum(1 for l, w in worst_per_call if l == 0 and w > 0) / max(n_bona, 1)
    far_emg = sum(1 for l, w in worst_per_call if l == 0 and w >= 3) / max(n_bona, 1)
    miss = sum(1 for l, w in worst_per_call if l == 1 and w == 0) / max(n_spoof, 1)

    degenerate = {}
    for name, sig in (
        ("silence", torch.zeros(cfg.CHUNK_SAMPLES)),
        ("white_noise", torch.randn(cfg.CHUNK_SAMPLES) * 0.05),
        ("dc_offset", torch.full((cfg.CHUNK_SAMPLES,), 0.5)),
        ("tone_1khz", 0.5 * torch.sin(2 * np.pi * 1000
                                      * torch.arange(cfg.CHUNK_SAMPLES) / cfg.SAMPLE_RATE)),
    ):
        r = M.process_chunk_sync(to_pcm16(sig), M.SessionState(), state)
        degenerate[name] = {
            "is_speech": bool(r["vad"]["is_speech"]),
            "raw_score": r["classification"]["raw_score"],
            "verdict": r["classification"]["verdict"],
        }

    print(f"\n  scored {len(labels)} calls / {len(chunk_scores)} speech chunks "
          f"in {elapsed:.0f}s  (skipped {skipped})")
    print(f"  VAD pass rate: {100 * vad_pass / max(vad_total, 1):.1f}%")
    print(f"\n  CHUNK-level EER : {ch_eer:6.2f}%  (thr {ch_thr:.4f})  "
          f"<- what ONE live decision is worth")
    print(f"  UTT-level   EER : {ut_eer:6.2f}%  (thr {ut_thr:.4f})  "
          f"<- what evaluate.py reports")
    print(f"  streaming cost  : {ch_eer - ut_eer:+6.2f} points\n")
    for k, v in dist.items():
        print(f"    {k:9s} n={v['n']:6d}  p05={v['p05']:.3f}  p50={v['p50']:.3f}  "
              f"mean={v['mean']:.3f}  p95={v['p95']:.3f}")
    # ── Feature-config / checkpoint mismatch detector ──────────────
    # A model fed the feature distribution it was NOT trained on collapses:
    # both classes pile up at the same value and separation vanishes. That looks
    # like "the model is broken" when the real cause is a config mismatch, so
    # name it explicitly rather than leaving someone to debug the model.
    separation = abs(dist["bonafide"]["p50"] - dist["spoof"]["p50"])
    mismatch = separation < 0.02
    if mismatch:
        print(f"\n  {'!' * 66}")
        print(f"  LIKELY FEATURE-CONFIG MISMATCH — results below are meaningless.")
        print(f"  bonafide p50={dist['bonafide']['p50']:.4f} vs "
              f"spoof p50={dist['spoof']['p50']:.4f}  (separation {separation:.4f})")
        print(f"  Feature normalization is currently "
              f"{'ON' if cfg.APPLY_FEATURE_NORM else 'OFF'}.")
        if cfg.APPLY_FEATURE_NORM:
            print(f"  This checkpoint was probably trained BEFORE D5.1. Re-run with:")
            print(f"      --legacy-features")
        else:
            print(f"  This checkpoint was probably trained WITH D5.1. Drop "
                  f"--legacy-features.")
        print(f"  {'!' * 66}")

    print(f"\n  AT SHIPPED THRESHOLDS:")
    print(f"    genuine callers flagged : {100 * far_any:5.1f}%  "
          f"({100 * far_emg:.1f}% escalate to EMERGENCY)")
    print(f"    spoof calls missed      : {100 * miss:5.1f}%")
    print(f"\n  degenerate inputs (must all be GENUINE):")
    ok = True
    for k, v in degenerate.items():
        flag = "" if v["verdict"] == "GENUINE" else "   <-- FAIL"
        ok &= v["verdict"] == "GENUINE"
        print(f"    {k:12s} speech={str(v['is_speech']):5s} "
              f"score={v['raw_score']:.4f} -> {v['verdict']}{flag}")

    payload = {
        "weights": args.weights,
        "feature_norm": bool(cfg.APPLY_FEATURE_NORM),
        "n_calls": len(labels), "n_chunks": len(chunk_scores),
        "seconds": round(elapsed, 1),
        "vad_pass_rate": round(vad_pass / max(vad_total, 1), 4),
        "chunk_level_eer_pct": round(ch_eer, 4),
        "utterance_level_eer_pct": round(ut_eer, 4),
        "streaming_cost_pts": round(ch_eer - ut_eer, 4),
        "score_distribution": dist,
        "at_shipped_thresholds": {
            "false_alarm_any": round(far_any, 4),
            "false_alarm_emergency": round(far_emg, 4),
            "spoof_missed": round(miss, 4),
        },
        "verdicts_per_chunk": dict(verdicts),
        "degenerate_inputs": degenerate,
        "degenerate_inputs_all_genuine": bool(ok),
        "class_separation_p50": round(float(separation), 4),
        "likely_feature_config_mismatch": bool(mismatch),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"\n  written -> {out}\n")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
