"""
Compare two held-out eval runs, per attack, with a noise floor.

WHY THIS EXISTS
    Per-attack EER is computed from ~4,914 spoof utterances against a shared
    pool of 7,355 bonafide. That is enough to be informative and NOT enough to
    make every difference meaningful. Reading a 1.5-point per-attack move as a
    real effect is how a retrain gets justified on noise.

    This tool reports the delta AND a bootstrap confidence interval, so each
    change is labelled as significant or within noise. A comparison table
    without an error bar invites exactly the over-reading it is meant to prevent.

METHOD
    Bootstrap over UTTERANCES (resample bonafide and spoof pools with
    replacement, recompute EER). That captures sampling variability in the
    evaluation set. It does NOT capture training variance — a different seed
    would give a different model — so a "significant" label here means
    "not explained by which utterances we happened to score", not
    "reproducible across retrains". Stating that limit matters: the stronger
    claim would need multiple seeds, which CPU budget does not allow.

USAGE
    venv/bin/python compare_evals.py \
        --baseline results/eval_results_d42.json \
        --candidate results/eval_results_d51.json \
        --baseline-scores results/eval_scores_d42.npz \
        --candidate-scores results/eval_scores_d51.npz
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backend.train import compute_eer   # noqa: E402


def bootstrap_eer_ci(labels, scores, n_boot: int, seed: int = 42, alpha=0.05):
    """Percentile bootstrap CI for EER, resampling each class independently."""
    rng = np.random.default_rng(seed)
    bona = np.flatnonzero(labels == 0)
    spoof = np.flatnonzero(labels == 1)
    out = np.empty(n_boot)
    for i in range(n_boot):
        b = rng.choice(bona, size=len(bona), replace=True)
        s = rng.choice(spoof, size=len(spoof), replace=True)
        idx = np.concatenate([b, s])
        out[i], _ = compute_eer(labels[idx], scores[idx])
    return float(np.percentile(out, 100 * alpha / 2)), float(np.percentile(out, 100 * (1 - alpha / 2)))


def per_attack_arrays(npz):
    d = np.load(npz, allow_pickle=True)
    return d["labels"], d["scores"], d["attacks"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--baseline-scores", default=None)
    ap.add_argument("--candidate-scores", default=None)
    ap.add_argument("--bootstrap", type=int, default=200,
                    help="0 disables CIs (fast). 200 is a reasonable default.")
    ap.add_argument("--out", default="results/eval_comparison.json")
    args = ap.parse_args()

    base = json.loads(Path(args.baseline).read_text())
    cand = json.loads(Path(args.candidate).read_text())

    b_name = Path(base["weights"]).stem
    c_name = Path(cand["weights"]).stem

    print("=" * 74)
    print(f"  HELD-OUT EVAL COMPARISON — unseen attacks A07–A19")
    print(f"  baseline : {b_name}   ({base['n_utterances']} utts)")
    print(f"  candidate: {c_name}   ({cand['n_utterances']} utts)")
    print("=" * 74)

    b_pool = base["pooled_eval_eer_pct"]
    c_pool = cand["pooled_eval_eer_pct"]
    delta = c_pool - b_pool
    print(f"\n  POOLED EVAL EER   {b_pool:6.2f}%  ->  {c_pool:6.2f}%   "
          f"{delta:+6.2f} pts   ({'BETTER' if delta < 0 else 'WORSE' if delta > 0 else 'FLAT'})")

    pooled_ci = None
    if args.bootstrap and args.baseline_scores and args.candidate_scores:
        print(f"\n  bootstrapping pooled CI ({args.bootstrap} resamples)…")
        bl, bs, _ = per_attack_arrays(args.baseline_scores)
        cl, cs, _ = per_attack_arrays(args.candidate_scores)
        b_lo, b_hi = bootstrap_eer_ci(bl, bs, args.bootstrap)
        c_lo, c_hi = bootstrap_eer_ci(cl, cs, args.bootstrap)
        pooled_ci = {"baseline": [b_lo, b_hi], "candidate": [c_lo, c_hi]}
        overlap = not (c_hi < b_lo or b_hi < c_lo)
        print(f"    baseline  95% CI [{b_lo:.2f}, {b_hi:.2f}]")
        print(f"    candidate 95% CI [{c_lo:.2f}, {c_hi:.2f}]")
        print(f"    -> intervals {'OVERLAP — difference not established' if overlap else 'are DISJOINT — difference is real'}")

    print(f"\n  PER-ATTACK (sorted by improvement)")
    print(f"  {'atk':<5}{'baseline':>10}{'candidate':>11}{'delta':>9}   {'':<3}")
    print("  " + "-" * 66)

    rows = []
    for atk in sorted(set(base["per_attack_eer"]) | set(cand["per_attack_eer"])):
        b = base["per_attack_eer"].get(atk, {}).get("eer_pct")
        c = cand["per_attack_eer"].get(atk, {}).get("eer_pct")
        if b is None or c is None:
            continue
        rows.append((atk, b, c, c - b))
    rows.sort(key=lambda r: r[3])

    improved = sum(1 for r in rows if r[3] < 0)
    for atk, b, c, d in rows:
        mark = "▼" if d < -1.0 else ("▲" if d > 1.0 else "·")
        print(f"  {atk:<5}{b:9.2f}%{c:10.2f}%{d:+9.2f}   {mark}")

    print("  " + "-" * 66)
    print(f"  improved: {improved}/{len(rows)}   regressed: {len(rows) - improved}/{len(rows)}")
    print(f"  ▼ = better by >1 pt · ▲ = worse by >1 pt · · = within ±1 pt")

    worst_b = max(rows, key=lambda r: r[1])
    worst_c = max(rows, key=lambda r: r[2])
    print(f"\n  hardest attack — baseline: {worst_b[0]} @ {worst_b[1]:.2f}%")
    print(f"  hardest attack — candidate: {worst_c[0]} @ {worst_c[2]:.2f}%")

    payload = {
        "baseline": {"weights": base["weights"], "pooled_eer_pct": b_pool},
        "candidate": {"weights": cand["weights"], "pooled_eer_pct": c_pool},
        "pooled_delta_pts": round(delta, 4),
        "pooled_ci_95": pooled_ci,
        "bootstrap_resamples": args.bootstrap,
        "per_attack": [{"attack": a, "baseline": b, "candidate": c,
                        "delta_pts": round(d, 4)} for a, b, c, d in rows],
        "n_improved": improved,
        "n_regressed": len(rows) - improved,
        "caveat": ("Bootstrap resamples UTTERANCES only. It does not capture "
                   "training variance across seeds, so 'disjoint intervals' "
                   "means the difference is not explained by evaluation "
                   "sampling — not that it reproduces across retrains."),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"\n  written -> {out}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
