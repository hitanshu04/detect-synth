"""
D7.5 — Fit score-fusion weights on DEV, then apply ONCE to eval.

WHY THIS SCRIPT EXISTS, AND WHY IT IS SEPARATE FROM THE DISCOVERY.
    Fusion of d42 + d62 was found by sweeping combinations ON THE EVAL SET and
    keeping the best (20.90%). That number is not reportable: the winner was
    chosen by looking at the answer. Anyone asking "how did you pick the fusion
    weights?" would be right to discard it.

    So the weight and both normalisation constants are fitted here on DEV
    (attacks A01-A06), and applied to eval exactly once. Whatever eval EER
    comes out is the honest number, including if the gain shrinks.

THE DEPLOYABILITY CONSTRAINT THAT SHAPES THE DESIGN.
    Two models produce scores on different scales, so they must be normalised
    before averaging. The obvious choice — z-normalise each split against its
    own mean/std — is unsupervised and standard, but it is NOT DEPLOYABLE: at
    serving time a single live call arrives and there is no batch to compute
    statistics over. A fusion that only works in batch would be a benchmark
    trick, not a product.

    Therefore the normalisation constants are FROZEN FROM DEV and applied
    verbatim to eval and to serving alike. This costs a little accuracy versus
    per-split normalisation and buys a system that actually runs on one call.
    That trade is the point.

WHY d42 AND d62 FUSE WELL — the finding this implements.
    They fail on DISJOINT attacks. Judged by pooled EER alone d62 looked like a
    failure (29.93% vs 24.90%), and it was nearly discarded on that basis. The
    per-attack table says otherwise:

        attack   d42     d62
        A07     43.69    2.49    <- d62 solves d42's WORST attack
        A16     28.24    1.52
        A19     15.69    0.30
        A10     39.21   76.40    <- d62 inverts
        A11     19.43   68.03

    d62's four inverted attacks dragged its average down and hid that it is
    dramatically better than d42 on nine others. Pooled metrics average a
    spectacular model and a broken one into a mediocre one.

Usage:
    venv/bin/python fit_fusion.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MODELS = ("d42", "d62")
RESULTS = Path("results")


def eer(bona: np.ndarray, spoof: np.ndarray) -> float:
    """Equal Error Rate (%). Prior-independent, so the 90%-spoof eval prior
    does not distort it."""
    scores = np.concatenate([bona, spoof])
    y = np.concatenate([np.zeros(len(bona)), np.ones(len(spoof))])
    order = np.argsort(-scores)
    y = y[order]
    pos, neg = y.sum(), len(y) - y.sum()
    far = np.cumsum(1 - y) / neg
    frr = 1 - np.cumsum(y) / pos
    i = np.nanargmin(np.abs(far - frr))
    return float((far[i] + frr[i]) / 2 * 100)


def load(split: str, model: str):
    """Return (scores, labels) sorted by utterance id so models align."""
    z = np.load(RESULTS / f"{split}_scores_{model}.npz", allow_pickle=True)
    order = np.argsort(z["ids"])
    return z["scores"][order], z["labels"][order], z["ids"][order]


def main() -> None:
    # ─── DEV: fit everything here ────────────────────────────────────────
    dev = {m: load("dev", m) for m in MODELS}
    ids = dev[MODELS[0]][2]
    for m in MODELS:
        assert (dev[m][2] == ids).all(), f"dev id mismatch for {m}"
    y_dev = dev[MODELS[0]][1]

    # Frozen normalisation constants — computed ONCE on dev, used forever.
    norm = {m: (float(dev[m][0].mean()), float(dev[m][0].std())) for m in MODELS}
    print("Frozen normalisation constants (fitted on dev, deployable as-is):")
    for m in MODELS:
        print(f"  {m}: mean={norm[m][0]:.6f}  std={norm[m][1]:.6f}")

    def norm_score(model: str, raw: np.ndarray) -> np.ndarray:
        mu, sd = norm[model]
        return (raw - mu) / sd

    zdev = {m: norm_score(m, dev[m][0]) for m in MODELS}

    print("\nDev EER (attacks A01-A06 — SEEN in training, not a headline):")
    for m in MODELS:
        print(f"  {m}: {eer(zdev[m][y_dev == 0], zdev[m][y_dev == 1]):.2f}%")

    # Sweep the mixing weight on DEV only.
    print("\nWeight sweep on DEV  (w * d42 + (1-w) * d62):")
    best_w, best_dev = None, None
    for w in np.round(np.arange(0.0, 1.01, 0.05), 2):
        f = w * zdev["d42"] + (1 - w) * zdev["d62"]
        e = eer(f[y_dev == 0], f[y_dev == 1])
        mark = ""
        if best_dev is None or e < best_dev:
            best_dev, best_w, mark = e, w, "  <<<"
        print(f"  w={w:.2f}  dev EER {e:6.2f}%{mark}")
    print(f"\nCHOSEN ON DEV: w={best_w:.2f}  (dev EER {best_dev:.2f}%)")

    # ─── EVAL: apply once, look once ─────────────────────────────────────
    ev = {m: load("eval", m) for m in MODELS}
    ids_e = ev[MODELS[0]][2]
    for m in MODELS:
        assert (ev[m][2] == ids_e).all(), f"eval id mismatch for {m}"
    y_ev = ev[MODELS[0]][1]
    atk = np.load(RESULTS / f"eval_scores_{MODELS[0]}.npz", allow_pickle=True)
    atk = atk["attacks"][np.argsort(atk["ids"])]

    zev = {m: norm_score(m, ev[m][0]) for m in MODELS}
    fused = best_w * zev["d42"] + (1 - best_w) * zev["d62"]

    base = eer(zev["d42"][y_ev == 0], zev["d42"][y_ev == 1])
    fus = eer(fused[y_ev == 0], fused[y_ev == 1])
    print("\n" + "=" * 62)
    print("  EVAL (unseen A07-A19) — weights fitted on dev, applied once")
    print("=" * 62)
    print(f"  d42 alone      : {base:.2f}%")
    print(f"  FUSED (w={best_w:.2f}) : {fus:.2f}%     gain {base - fus:+.2f} points")

    # Paired bootstrap over utterances.
    rng = np.random.default_rng(0)
    bi, si = np.where(y_ev == 0)[0], np.where(y_ev == 1)[0]
    diffs = []
    for _ in range(1000):
        b = rng.choice(bi, len(bi), replace=True)
        s = rng.choice(si, len(si), replace=True)
        diffs.append(eer(zev["d42"][b], zev["d42"][s]) - eer(fused[b], fused[s]))
    d = np.array(diffs)
    lo, hi = np.percentile(d, [2.5, 97.5])
    print(f"  bootstrap gain : {d.mean():+.2f} pts   95% CI [{lo:+.2f}, {hi:+.2f}]")
    print(f"  VERDICT        : {'REAL (CI excludes 0)' if lo > 0 else 'NOT SIGNIFICANT'}")
    print("  NOTE: the bootstrap resamples utterances only. It says nothing")
    print("        about variance across training seeds.")

    print("\n  Per-attack:")
    print(f"    {'atk':<6}{'d42':>8}{'d62':>8}{'FUSED':>8}{'gain':>8}")
    per_attack = {}
    for a in sorted(set(atk[y_ev == 1])):
        e42 = eer(zev["d42"][y_ev == 0], zev["d42"][(y_ev == 1) & (atk == a)])
        e62 = eer(zev["d62"][y_ev == 0], zev["d62"][(y_ev == 1) & (atk == a)])
        ef = eer(fused[y_ev == 0], fused[(y_ev == 1) & (atk == a)])
        per_attack[a] = {"d42": e42, "d62": e62, "fused": ef}
        print(f"    {a:<6}{e42:8.2f}{e62:8.2f}{ef:8.2f}{ef - e42:+8.2f}")

    out = RESULTS / "fusion_d42_d62.json"
    out.write_text(json.dumps({
        "weight_d42": float(best_w),
        "weight_d62": float(1 - best_w),
        "norm": {m: {"mean": norm[m][0], "std": norm[m][1]} for m in MODELS},
        "dev_eer_pct": best_dev,
        "eval_eer_pct": fus,
        "eval_eer_d42_alone_pct": base,
        "gain_points": base - fus,
        "bootstrap_ci_95": [float(lo), float(hi)],
        "per_attack": per_attack,
        "note": "Weights and normalisation fitted on DEV (A01-A06), applied "
                "once to EVAL (A07-A19). Constants are frozen so the fusion is "
                "deployable on a single live call, not batch-only.",
    }, indent=2))
    print(f"\n  wrote {out}")


if __name__ == "__main__":
    main()
