"""
Read-only diagnosis of WHY specific eval attacks fail — using the cached scores
from the completed eval run (results/eval_scores.npz). NO training, NO audio,
NO model load. This is the "verify cheaply BEFORE any retrain" step the project
rule demands: we do not launch a training run on a guess.

The key question: for a hard attack (A07 @ 60% EER, A10 @ 54%), is the model
  (a) UNCERTAIN — spoof scores overlap the bonafide cloud (no separation), or
  (b) INVERTED/CONFUSED — spoof scores land BELOW bonafide (the model is
      confidently calling these fakes "real")?
EER > 50% is the signature of (b): the score is anti-correlated with truth for
that attack. That distinction decides whether targeted augmentation can help.

    venv/bin/python analyze_eval_scores.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

CACHE = Path("results/eval_scores.npz")
POOLED_THR = 0.348149  # from results/eval_results.json


def q(a: np.ndarray, p: float) -> float:
    return float(np.percentile(a, p)) if len(a) else float("nan")


def main() -> None:
    d = np.load(CACHE, allow_pickle=True)
    scores = d["scores"].astype(np.float64)
    labels = d["labels"].astype(np.int64)
    attacks = d["attacks"].astype(str)

    bona = scores[labels == 0]
    print(f"Loaded {len(scores)} eval utterances "
          f"({(labels == 0).sum()} bonafide, {(labels == 1).sum()} spoof)")
    print(f"\nBONAFIDE score distribution (higher = model thinks 'fake'):")
    print(f"  p10={q(bona,10):.3f}  median={q(bona,50):.3f}  "
          f"mean={bona.mean():.3f}  p90={q(bona,90):.3f}")
    bona_med = q(bona, 50)

    # Per-attack: where do this attack's spoof scores sit vs bonafide?
    atks = sorted(set(a for a in attacks if a != "-"))
    print(f"\n{'atk':4} {'spoof_med':>9} {'bona_med':>8} {'gap':>7} "
          f"{'%called_real':>12}   verdict")
    print("-" * 68)
    rows = []
    for atk in atks:
        m = (attacks == atk) & (labels == 1)
        sp = scores[m]
        sp_med = q(sp, 50)
        gap = sp_med - bona_med  # >0 = separated the right way; <0 = INVERTED
        pct_called_real = float((sp < POOLED_THR).mean() * 100)  # missed spoofs
        if gap <= 0:
            verdict = "INVERTED — model calls these 'real'"
        elif gap < 0.10:
            verdict = "weak separation"
        else:
            verdict = "well separated"
        rows.append((atk, sp_med, gap, pct_called_real, verdict))
        print(f"{atk:4} {sp_med:9.3f} {bona_med:8.3f} {gap:+7.3f} "
              f"{pct_called_real:11.1f}%   {verdict}")

    print("-" * 68)
    inverted = [r[0] for r in rows if r[2] <= 0]
    weak = [r[0] for r in rows if 0 < r[2] < 0.10]
    print(f"INVERTED (confidently wrong): {inverted or 'none'}")
    print(f"WEAK separation:              {weak or 'none'}")
    print("\nReading: INVERTED attacks are the real problem — the model has "
          "learned features that fire on genuine voice but MISS these vocoders. "
          "That is a coverage gap (fixable with targeted augmentation/features), "
          "not random noise.")


if __name__ == "__main__":
    main()
