"""
Phase 4 — Per-chunk CPU latency benchmark (backs the "real-time" claim honestly).

The live server (backend/main.py → process_chunk_sync) scores one 500ms chunk
at a time on CPU. The real-time claim is only true if scoring one chunk takes
well under 500ms — otherwise the server falls behind the stream. This script
measures that end-to-end per-chunk cost on the SAME operations the server runs,
and reports P50/P90/P99 (tail latency is what determines whether a live call
ever stutters, so the percentiles — not just the mean — are the honest metric).

What it times, mirroring process_chunk_sync's scored path:
    int16 bytes → tensor → fit_length → preprocess_chunk → feature_engine → model
The VAD gate is excluded (it's a cheap pre-filter that SKIPS work on silence,
so including it would only ever make our numbers look better — we report the
worst case: every chunk is speech and gets fully scored).

Grad-CAM is measured SEPARATELY: it only runs when score ≥ GRADCAM_THRESHOLD
(threat frames), so folding it into every-chunk latency would misrepresent the
common case. We report both "score-only" (every chunk) and "score+gradcam"
(threat chunk) so the picture is complete and honest.

Usage:
    venv/bin/python benchmark_latency.py                 # synthetic audio, 500 iters
    venv/bin/python benchmark_latency.py --iters 1000 --threads 1
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from backend.audio import preprocess_chunk, fit_length
from backend.config import Config
from backend.features import TelephonyFeatureFusionEngine
from backend.model import DetectSynthNet, conditional_gradcam


def _percentiles(times_ms: list[float]) -> dict[str, float]:
    a = np.array(times_ms, dtype=np.float64)
    return {
        "mean": round(float(a.mean()), 3),
        "p50": round(float(np.percentile(a, 50)), 3),
        "p90": round(float(np.percentile(a, 90)), 3),
        "p99": round(float(np.percentile(a, 99)), 3),
        "max": round(float(a.max()), 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Per-chunk CPU latency benchmark")
    ap.add_argument("--weights", default="weights/detect_synth.pth")
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--threads", type=int, default=1,
                    help="torch CPU threads (server serves 1 chunk/thread via "
                         "asyncio.to_thread; 1 = honest single-request latency).")
    ap.add_argument("--out", default="results/latency_results.json")
    args = ap.parse_args()

    torch.manual_seed(0)
    torch.set_num_threads(max(1, args.threads))
    config = Config()
    device = torch.device("cpu")

    # ─── Load the served model + feature engine (eval/FP32, as in production) ─
    model = DetectSynthNet(config).to(device).eval()
    weights = Path(args.weights)
    if weights.exists():
        model.load_state_dict(
            torch.load(weights, map_location=device, weights_only=True)
        )
        print(f"Loaded weights: {weights}")
    else:
        print(f"WARNING: {weights} not found — timing UNTRAINED weights "
              f"(latency is weight-independent, so this is fine for timing).")
    feature_engine = TelephonyFeatureFusionEngine(config).to(device).eval()

    # ─── Build a realistic 500ms int16 PCM chunk (speech-like) ───────────
    # Latency is independent of the audio content, but we use a speech-shaped
    # signal so the run is representative and the score is above 0 for the
    # Grad-CAM path.
    n = config.CHUNK_SAMPLES
    t = torch.linspace(0, config.CHUNK_DURATION_MS / 1000.0, n)
    wave = (0.5 * torch.sin(2 * torch.pi * 220 * t)
            + 0.2 * torch.sin(2 * torch.pi * 440 * t)
            + 0.05 * torch.randn(n))
    wave = wave / wave.abs().max()
    frame_bytes = (wave.numpy() * 32767).astype(np.int16).tobytes()

    def score_once() -> float:
        """One full scored-chunk pass — exactly process_chunk_sync's hot path."""
        raw = np.frombuffer(frame_bytes, dtype=np.int16).copy()
        x = torch.from_numpy(raw).to(device).float() / 32768.0
        x = fit_length(x, config.CHUNK_SAMPLES)
        x = preprocess_chunk(x, config)
        feats = feature_engine(x).unsqueeze(0)          # [1,2,64,32]
        with torch.no_grad():
            return float(model(feats).squeeze().item())

    # ─── Warmup (first calls pay lazy-init/allocator costs; not representative) ─
    for _ in range(args.warmup):
        score_once()

    # ─── Time the score-only path (every chunk pays this) ────────────────
    score_ms: list[float] = []
    for _ in range(args.iters):
        t0 = time.perf_counter()
        score = score_once()
        score_ms.append((time.perf_counter() - t0) * 1000.0)

    # ─── Time the score + Grad-CAM path (only threat chunks pay this) ────
    # Force the Grad-CAM branch by passing threshold 0 so we measure its true
    # cost regardless of the synthetic score.
    feats = feature_engine(preprocess_chunk(
        fit_length(torch.from_numpy(
            np.frombuffer(frame_bytes, dtype=np.int16).copy()
        ).float() / 32768.0, config.CHUNK_SAMPLES), config)).unsqueeze(0)
    for _ in range(args.warmup):
        conditional_gradcam(model, feats, score=1.0, threshold=0.0)
    gradcam_ms: list[float] = []
    for _ in range(max(args.iters // 5, 20)):  # fewer iters; it's the rare path
        t0 = time.perf_counter()
        conditional_gradcam(model, feats, score=1.0, threshold=0.0)
        gradcam_ms.append((time.perf_counter() - t0) * 1000.0)

    score_stats = _percentiles(score_ms)
    gradcam_stats = _percentiles(gradcam_ms)
    budget = float(config.CHUNK_DURATION_MS)
    realtime_factor = round(budget / score_stats["p99"], 1)

    # ─── Report ──────────────────────────────────────────────────────────
    print("\n" + "=" * 64)
    print("  DETECT-SYNTH — PER-CHUNK CPU LATENCY")
    print("=" * 64)
    print(f"  Device: CPU │ threads={args.threads} │ iters={args.iters} │ "
          f"chunk={config.CHUNK_DURATION_MS}ms ({config.CHUNK_SAMPLES} samp)")
    print("-" * 64)
    print("  Score-only (EVERY chunk: preprocess → features → model):")
    for k in ("mean", "p50", "p90", "p99", "max"):
        print(f"    {k.upper():4}: {score_stats[k]:7.3f} ms")
    print("-" * 64)
    print("  + Grad-CAM (ONLY threat chunks, score ≥ threshold):")
    for k in ("mean", "p50", "p90", "p99"):
        print(f"    {k.upper():4}: {gradcam_stats[k]:7.3f} ms")
    print("-" * 64)
    print(f"  Real-time budget: {budget:.0f} ms/chunk")
    print(f"  Score P99 = {score_stats['p99']:.1f} ms  →  {realtime_factor}× "
          f"faster than real-time (headroom for concurrency).")
    print("=" * 64)

    summary = {
        "device": "cpu",
        "threads": args.threads,
        "iters": args.iters,
        "chunk_ms": config.CHUNK_DURATION_MS,
        "chunk_samples": config.CHUNK_SAMPLES,
        "score_only_ms": score_stats,
        "score_plus_gradcam_ms": gradcam_stats,
        "realtime_budget_ms": budget,
        "realtime_factor_at_p99": realtime_factor,
        "note": ("Score-only path = every chunk; matches process_chunk_sync. "
                 "Grad-CAM is a conditional threat-only post-process."),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
