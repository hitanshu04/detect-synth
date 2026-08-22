"""
Threshold calibration — turn the verdict ladder from magic constants into an
output of measurement.

THE PROBLEM THIS SOLVES
    EMERGENCY 0.85 / SYNTHETIC 0.70 / SUSPICIOUS 0.55 were never derived from
    anything. Measured over 800 dev calls through the real serving path, they
    put the product here:

        44.5% of GENUINE callers flagged   (9.2% escalated to EMERGENCY)
         7.0% of spoof calls missed

    Flagging nearly half of real callers is not a usable operating point, and it
    is the reason a live demo "looks broken" even when the model is fine. The
    model is not the problem; the decision layer was never calibrated.

METHOD
    1. SCORE PASS — drive the real process_chunk_sync() over dev calls once and
       record, per call, the ordered (raw_score, is_speech) sequence. Cached to
       .npz, so every later sweep is instant and needs no model.
    2. POLICY SWEEP — replay those fixed sequences through the REAL
       backend.main.classify_verdict() under candidate thresholds. Because the
       scores are frozen, this isolates the DECISION layer from the MODEL: any
       improvement is free and needs no retraining.

    Replay calls the shipped classify_verdict() rather than reimplementing the
    ladder, so this tool cannot silently drift from the server.

TIERED DESIGN
    One threshold cannot serve three tiers. Each is calibrated to its own
    false-alarm budget against genuine callers:

        SUSPICIOUS  loose   — a soft warning; some nuisance is acceptable
        SYNTHETIC   medium  — a real flag
        EMERGENCY   tight   — a hard block; must almost never fire on a human

USAGE
    venv/bin/python calibrate_thresholds.py --weights weights/detect_synth.d51.pth
    venv/bin/python calibrate_thresholds.py --weights ... --far-emergency 0.01
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from backend import main as M                    # noqa: E402
from verify_engine import (                      # noqa: E402
    VERDICT_RANK, build_state, score_calls,
)


def replay_call(seq, cfg, window: int = 3) -> int:
    """Replay one call's frozen score sequence through the REAL verdict ladder.

    Mirrors process_chunk_sync's decision section exactly:
      - non-speech chunks contribute raw_score 0.0 and do not enter the window
      - the smoother is a median over the last `window` SPEECH scores
      - consecutive-threat hysteresis drives the EMERGENCY/SYNTHETIC tiers
    Returns the WORST verdict rank reached at any point in the call, because
    that is what a human operator would act on.
    """
    win: list[float] = []
    consec = 0
    worst = 0
    for raw, is_speech, _ in seq:
        if is_speech:
            win.append(raw)
            if len(win) > window:
                win.pop(0)
        else:
            raw = 0.0
        if raw >= cfg.THREAT_INCREMENT_THRESHOLD:
            consec += 1
        else:
            consec = 0
        smoothed = float(statistics.median(win)) if win else 0.0
        verdict, _ = M.classify_verdict(raw, smoothed, consec, cfg)
        worst = max(worst, VERDICT_RANK[verdict])
    return worst


def evaluate_policy(labels, calls, cfg):
    worst = np.array([replay_call(c, cfg) for c in calls])
    bona, spoof = worst[labels == 0], worst[labels == 1]
    return {
        "far_any": float((bona > 0).mean()),
        "far_suspicious_up": float((bona >= 1).mean()),
        "far_synthetic_up": float((bona >= 2).mean()),
        "far_emergency": float((bona >= 3).mean()),
        "detect_any": float((spoof > 0).mean()),
        "detect_synthetic_up": float((spoof >= 2).mean()),
        "detect_emergency": float((spoof >= 3).mean()),
        "miss": float((spoof == 0).mean()),
    }


def solve_tier(labels, calls, base_cfg, tier: str, target_far: float,
               grid) -> tuple[float, dict]:
    """Lowest threshold for `tier` whose false-alarm rate stays within budget.

    Lower threshold = more sensitive, so we walk upward and take the first value
    that satisfies the budget. Every candidate is evaluated by full replay
    through the real ladder — no closed-form approximation.
    """
    key = {"EMERGENCY": "far_emergency",
           "SYNTHETIC": "far_synthetic_up",
           "SUSPICIOUS": "far_suspicious_up"}[tier]
    field = f"{tier}_THRESHOLD"
    best = (grid[-1], None)
    for thr in grid:
        cfg = replace(base_cfg, **{field: float(thr)})
        res = evaluate_policy(labels, calls, cfg)
        if res[key] <= target_far:
            return float(thr), res
        best = (float(thr), res)
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data-dir", default="/Users/apple/Downloads/archive/LA/LA")
    ap.add_argument("--n", type=int, default=400, help="utterances per class")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--far-emergency", type=float, default=0.02,
                    help="max fraction of GENUINE callers allowed to hit EMERGENCY")
    ap.add_argument("--far-synthetic", type=float, default=0.10)
    ap.add_argument("--far-suspicious", type=float, default=0.30)
    ap.add_argument("--cache", default="results/calibration_scores.npz")
    ap.add_argument("--out", default="results/threshold_calibration.json")
    ap.add_argument("--rescore", action="store_true", help="ignore the cache")
    ap.add_argument("--legacy-features", action="store_true",
                    help="disable D5.1 normalization — REQUIRED for pre-D5.1 "
                         "checkpoints (d41, d42 and earlier)")
    ap.add_argument("--fusion", action="store_true",
                    help="Score through the D7.5 two-model ensemble instead of "
                         "a single checkpoint. Measured 24.90%% -> 20.26%% eval "
                         "EER. Raises the wire rate to the highest member rate "
                         "so the 16 kHz member is not fed upsampled 8 kHz audio.")
    args = ap.parse_args()

    cache = Path(args.cache)
    if cache.exists() and not args.rescore:
        d = np.load(cache, allow_pickle=True)
        labels, calls = d["labels"], list(d["calls"])
        stored = str(d["weights"]) if "weights" in d else "?"
        print(f"loaded cached score pass: {len(calls)} calls  (weights: {stored})")
        if stored != args.weights:
            print(f"  WARNING: cache was built from {stored}, not {args.weights}. "
                  f"Use --rescore.")
        cfg0 = build_state(args.weights,
                           legacy_features=args.legacy_features,
                           fusion=args.fusion).config
    else:
        print("STAGE 1 — score pass through the real serving path")
        state = build_state(args.weights,
                            legacy_features=args.legacy_features,
                           fusion=args.fusion)
        cfg0 = state.config
        labels, calls, skipped = score_calls(state, Path(args.data_dir),
                                             args.n, args.seed)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, labels=labels, calls=np.array(calls, dtype=object),
                 weights=args.weights)
        print(f"  {len(calls)} calls scored (skipped {skipped}) -> cached {cache}")

    print(f"\n  feature norm: {'ON' if cfg0.APPLY_FEATURE_NORM else 'OFF'}")
    print(f"  calls: {len(calls)}  ({int((labels == 0).sum())} genuine / "
          f"{int((labels == 1).sum())} spoof)\n")

    shipped = evaluate_policy(labels, calls, cfg0)
    print("CURRENT (shipped thresholds "
          f"{cfg0.EMERGENCY_THRESHOLD}/{cfg0.SYNTHETIC_THRESHOLD}/"
          f"{cfg0.SUSPICIOUS_THRESHOLD})")
    print(f"    genuine callers flagged : {100 * shipped['far_any']:5.1f}%")
    print(f"    ... reaching EMERGENCY  : {100 * shipped['far_emergency']:5.1f}%")
    print(f"    spoof calls missed      : {100 * shipped['miss']:5.1f}%")
    print(f"    spoof caught SYNTHETIC+ : {100 * shipped['detect_synthetic_up']:5.1f}%")

    grid = np.round(np.arange(0.30, 1.0005, 0.005), 4)
    print(f"\nSTAGE 2 — policy sweep ({len(grid)} thresholds per tier, "
          f"full replay through classify_verdict)\n")

    targets = {"EMERGENCY": args.far_emergency,
               "SYNTHETIC": args.far_synthetic,
               "SUSPICIOUS": args.far_suspicious}
    solved, detail = {}, {}
    for tier in ("EMERGENCY", "SYNTHETIC", "SUSPICIOUS"):
        thr, res = solve_tier(labels, calls, cfg0, tier, targets[tier], grid)
        solved[tier] = thr
        detail[tier] = res
        print(f"  {tier:11s} budget {100 * targets[tier]:4.1f}% false alarm "
              f"-> threshold {thr:.3f}")

    # Enforce ladder monotonicity: SUSPICIOUS <= SYNTHETIC <= EMERGENCY.
    # Without this an inverted ladder makes a tier unreachable.
    solved["SYNTHETIC"] = min(solved["SYNTHETIC"], solved["EMERGENCY"])
    solved["SUSPICIOUS"] = min(solved["SUSPICIOUS"], solved["SYNTHETIC"])

    final_cfg = replace(
        cfg0,
        EMERGENCY_THRESHOLD=solved["EMERGENCY"],
        SYNTHETIC_THRESHOLD=solved["SYNTHETIC"],
        SUSPICIOUS_THRESHOLD=solved["SUSPICIOUS"],
        SUSPICIOUS_RAW_THRESHOLD=min(cfg0.SUSPICIOUS_RAW_THRESHOLD,
                                     solved["SUSPICIOUS"]),
    )
    final = evaluate_policy(labels, calls, final_cfg)

    print("\nCALIBRATED (after enforcing ladder monotonicity)")
    print(f"    genuine callers flagged : {100 * final['far_any']:5.1f}%   "
          f"(was {100 * shipped['far_any']:.1f}%)")
    print(f"    ... reaching EMERGENCY  : {100 * final['far_emergency']:5.1f}%   "
          f"(was {100 * shipped['far_emergency']:.1f}%)")
    print(f"    spoof calls missed      : {100 * final['miss']:5.1f}%   "
          f"(was {100 * shipped['miss']:.1f}%)")
    print(f"    spoof caught SYNTHETIC+ : {100 * final['detect_synthetic_up']:5.1f}%   "
          f"(was {100 * shipped['detect_synthetic_up']:.1f}%)")

    print("\nPaste into backend/config.py §4:\n")
    print(f"    EMERGENCY_THRESHOLD: float = {solved['EMERGENCY']:.3f}")
    print(f"    SYNTHETIC_THRESHOLD: float = {solved['SYNTHETIC']:.3f}")
    print(f"    SUSPICIOUS_THRESHOLD: float = {solved['SUSPICIOUS']:.3f}")
    print(f"    SUSPICIOUS_RAW_THRESHOLD: float = "
          f"{final_cfg.SUSPICIOUS_RAW_THRESHOLD:.3f}")

    payload = {
        "weights": args.weights,
        "feature_norm": bool(cfg0.APPLY_FEATURE_NORM),
        "n_calls": len(calls),
        "budgets": targets,
        "shipped": {"thresholds": {"EMERGENCY": cfg0.EMERGENCY_THRESHOLD,
                                   "SYNTHETIC": cfg0.SYNTHETIC_THRESHOLD,
                                   "SUSPICIOUS": cfg0.SUSPICIOUS_THRESHOLD},
                    "result": shipped},
        "calibrated": {"thresholds": solved, "result": final},
        "note": "Replayed through backend.main.classify_verdict on frozen "
                "per-chunk scores; isolates the decision layer from the model. "
                "Calibrated on the DEV split — thresholds derived here are not "
                "validated on unseen attacks until re-measured on eval.",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"\nwritten -> {out}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
