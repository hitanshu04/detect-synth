"""
Phase 4 — Honest held-out evaluation on the ASVspoof 2019 LA **eval** split.

This is THE generalization number. train/dev share attacks A01–A06, so a good
dev EER can partly be memorization. The eval split contains 13 UNSEEN attacks
(A07–A19) the model never trained on — EER here is the honest measure of "does
this detector work on synthesis methods it has never encountered?". It is
almost always higher than dev, and that gap is the truth an interviewer probes.

Design (why this is trustworthy, not just another script):
  • It reuses `backend.train.score_utterances` VERBATIM — the exact full-utterance
    MEAN scoring that produced the 16.72% dev headline. Same code → the dev and
    eval numbers are directly comparable and no second scoring path can drift.
  • The eval split stays QUARANTINED elsewhere: `ASVspoofDataset` still refuses
    split="eval". This script is the ONE sanctioned reader of eval, and it only
    ever *scores* (never trains, never selects a model, never touches weights).
  • Scores are cached to disk incrementally (this CPU laptop sleeps): a resumed
    run reloads completed scores and skips re-computing them. A ~45-min pass is
    never lost to a nap.
  • Reports pooled eval EER + a per-attack EER breakdown (each attack vs the
    shared bonafide pool) so we can see WHICH synthesis methods fool it.

Usage:
    venv/bin/python evaluate.py --data-dir /path/to/LA/LA
    venv/bin/python evaluate.py --data-dir /path/to/LA/LA --limit-per-class 500   # fast smoke

Held-out discipline: run this ONCE for the headline. Repeatedly tuning against
eval would turn it into a second dev set (test-set leakage by the back door).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from backend.config import Config                              # noqa: E402
from backend.features import TelephonyFeatureFusionEngine      # noqa: E402
from backend.main import _check_feature_compatibility          # noqa: E402
from backend.model import DetectSynthNet                       # noqa: E402
from backend.train import compute_eer, score_utterances        # noqa: E402

# The protocol + audio live under these fixed ASVspoof paths.
_EVAL_AUDIO_SUBDIR = Path("ASVspoof2019_LA_eval") / "flac"
_EVAL_PROTOCOL = (
    Path("ASVspoof2019_LA_cm_protocols") / "ASVspoof2019.LA.cm.eval.trl.txt"
)
# Dev shares attacks A01-A06 with training, so it measures memorisation, NOT
# detection — never quote a dev number as a headline (D5.11 measured that dev
# predicts the direction of an eval change only 43-49% of the time). It is
# supported here for exactly one legitimate purpose: choosing hyper-parameters
# that must NOT be tuned on eval, such as score-fusion weights (D7.5). Tuning
# a fusion on eval and then reporting that same eval number is the classic way
# to publish a result that does not reproduce.
_DEV_AUDIO_SUBDIR = Path("ASVspoof2019_LA_dev") / "flac"
_DEV_PROTOCOL = (
    Path("ASVspoof2019_LA_cm_protocols") / "ASVspoof2019.LA.cm.dev.trl.txt"
)
_SPLITS = {
    "eval": (_EVAL_PROTOCOL, _EVAL_AUDIO_SUBDIR),
    "dev": (_DEV_PROTOCOL, _DEV_AUDIO_SUBDIR),
}


def parse_eval_protocol(
    data_dir: Path,
    split: str = "eval",
) -> tuple[list[tuple[str, int]], list[str]]:
    """Parse a CM protocol → (samples, attacks) aligned by index.

    samples[i] = (utterance_id, label)  label 0=bonafide, 1=spoof
    attacks[i] = attack tag ("A07".."A19" for eval, "A01".."A06" for dev,
                 or "-" for bonafide)

    We parse it here (not via ASVspoofDataset) precisely BECAUSE the Dataset
    quarantines eval — that guard must stay intact so no training code can ever
    load eval by accident. This script is the single sanctioned exception.
    """
    rel, _ = _SPLITS[split]
    protocol = data_dir / rel
    if not protocol.exists():
        raise FileNotFoundError(
            f"{split} protocol not found: {protocol}\n"
            f"Expected the full ASVspoof 2019 LA dataset under --data-dir."
        )
    samples: list[tuple[str, int]] = []
    attacks: list[str] = []
    with open(protocol, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                utt_id = parts[1]
                attack = parts[3]      # A07..A19 or "-"
                label = 0 if parts[4] == "bonafide" else 1
                samples.append((utt_id, label))
                attacks.append(attack)
    return samples, attacks


def balanced_per_class_subset(
    samples: list[tuple[str, int]],
    attacks: list[str],
    per_class: int,
    seed: int,
) -> tuple[list[tuple[str, int]], list[str]]:
    """Fast-smoke subset: `per_class` bonafide + `per_class` spoof, seed-fixed.

    Keeps attack tags aligned so the per-attack breakdown still works on a
    subset. Only used with --limit-per-class; the headline run scores ALL eval.
    """
    rng = np.random.default_rng(seed)
    bona_idx = [i for i, (_, l) in enumerate(samples) if l == 0]
    spoof_idx = [i for i, (_, l) in enumerate(samples) if l == 1]
    if per_class < len(bona_idx):
        bona_idx = sorted(rng.choice(bona_idx, size=per_class, replace=False))
    if per_class < len(spoof_idx):
        spoof_idx = sorted(rng.choice(spoof_idx, size=per_class, replace=False))
    keep = bona_idx + spoof_idx
    return [samples[i] for i in keep], [attacks[i] for i in keep]


def main() -> None:
    ap = argparse.ArgumentParser(description="ASVspoof LA eval-split honest EER")
    ap.add_argument("--data-dir", required=True, help="Root of ASVspoof 2019 LA")
    ap.add_argument("--weights", default="weights/detect_synth.pth")
    ap.add_argument("--limit-per-class", type=int, default=0,
                    help="0 = full eval (headline). >0 = balanced smoke subset.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split", choices=("eval", "dev"), default="eval",
                    help="Which CM protocol to score. 'eval' = unseen attacks "
                         "A07-A19, the ONLY headline number. 'dev' = A01-A06, "
                         "which training also saw, so it measures memorisation "
                         "— use it only to fit things that must not touch eval, "
                         "such as fusion weights (D7.5).")
    ap.add_argument("--out", default="results/eval_results.json",
                    help="Where to write the JSON results summary.")
    ap.add_argument("--cache", default=None,
                    help="Score cache .npz (default: alongside --out). Enables "
                         "sleep-safe resume of a long run.")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    # ─── Build the config FROM THE CHECKPOINT'S SIDECAR (D6.3) ──────────
    # A checkpoint is only meaningful with the feature configuration it was
    # trained on (D5.4). Assuming Config() defaults here made `evaluate.py`
    # unable to score any model trained with non-default geometry: d62 (16 kHz,
    # 128 mel) failed with a `size mismatch [128, 3584] vs [128, 1024]`.
    #
    # That failure was LOUD — strict=True caught it — which is the correct
    # behaviour and far better than silently scoring a mismatched model. But
    # refusing to run at all is not good enough when the sidecar already records
    # exactly what is needed. Read it, and the evaluator adapts to any
    # checkpoint automatically instead of hardcoding one geometry.
    config = Config()
    _meta_path = Path(args.weights + ".meta.json")
    if _meta_path.exists():
        try:
            _fc = json.loads(_meta_path.read_text()).get("feature_config", {})
            _over = {}
            for _k, _cfg_key in (
                ("sample_rate", "SAMPLE_RATE"), ("n_fft", "N_FFT"),
                ("hop_length", "HOP_LENGTH"), ("n_mels", "N_MELS"),
                ("n_lfcc", "N_LFCC"), ("apply_bandpass", "APPLY_BANDPASS"),
                ("apply_feature_norm", "APPLY_FEATURE_NORM"),
            ):
                if _k in _fc:
                    _over[_cfg_key] = _fc[_k]
            # FEATURE_FREQ_BINS must track n_mels or the fusion tensor and the
            # trained trunk disagree on height.
            if "n_mels" in _fc:
                _over["FEATURE_FREQ_BINS"] = _fc["n_mels"]
            if _over:
                from dataclasses import replace as _replace
                config = _replace(config, **_over)
                print(f"Config from sidecar: sample_rate={config.SAMPLE_RATE} "
                      f"n_mels={config.N_MELS} "
                      f"feature_norm={config.APPLY_FEATURE_NORM} "
                      f"-> fingerprint {config.feature_fingerprint()}")
        except Exception as _e:
            print(f"WARNING: could not read sidecar ({_e}); using Config() defaults.")
    else:
        print(f"No sidecar at {_meta_path.name}; using Config() defaults. "
              f"If this checkpoint used non-default geometry the load will fail "
              f"loudly rather than score something meaningless.")

    device = torch.device("cpu")
    data_dir = Path(args.data_dir)
    audio_dir = data_dir / _SPLITS[args.split][1]
    if not audio_dir.exists():
        raise FileNotFoundError(f"Eval audio dir not found: {audio_dir}")

    # ─── Load the trained model (the ONE we serve; never modified here) ──
    print(f"Loading model: {args.weights}")
    model = DetectSynthNet(config).to(device).eval()
    state = torch.load(args.weights, map_location=device, weights_only=True)
    model.load_state_dict(state)
    feature_engine = TelephonyFeatureFusionEngine(config).to(device).eval()

    # ─── Feature-config guard (DECISION.md D5.4 / D5.9) ──────────────────
    # This script has its own load path, so it does NOT go through
    # backend.main.load_model and would otherwise bypass the D5.4 guard
    # entirely. That matters more here than anywhere else: this is the script
    # that produces the HEADLINE number. Scoring a pre-D5.1 checkpoint under
    # D5.1 normalization yields ~55% EER with confident-looking scores and no
    # error — a fabricated headline, arrived at honestly.
    #
    # Refusing (not just warning) is right here, unlike in the server: a wrong
    # number published as a result is worse than no number, and there is no
    # live traffic to keep up.
    status = _check_feature_compatibility(Path(args.weights), config)
    if not status.get("verified"):
        reason = status.get("reason")
        msg = (
            f"\nFEATURE-CONFIG CHECK FAILED for {args.weights}: {reason}\n"
            f"  running config fingerprint : {status.get('expected')}\n"
            f"  checkpoint fingerprint     : {status.get('found', 'unknown')}\n"
        )
        if reason == "mismatch":
            raise SystemExit(
                msg +
                "  This checkpoint was trained on a DIFFERENT feature distribution.\n"
                "  Scoring it here would produce a meaningless headline number.\n"
                "  Either evaluate a checkpoint trained with this configuration, or\n"
                "  set the feature settings to match (e.g. APPLY_FEATURE_NORM=false\n"
                "  for pre-D5.1 checkpoints such as d41/d42)."
            )
        print(msg + "  No sidecar found — cannot verify. Proceeding, but if the\n"
                    "  per-class scores look uniformly confident, suspect a mismatch.")
    else:
        print(f"Feature config verified (fingerprint {status['expected'] if 'expected' in status else status.get('fingerprint')}).")

    # ─── Parse eval protocol (the sanctioned reader) ─────────────────────
    samples, attacks = parse_eval_protocol(data_dir, args.split)
    n_bona = sum(1 for _, l in samples if l == 0)
    n_spoof = len(samples) - n_bona
    print(f"Eval protocol: {len(samples)} utterances "
          f"({n_bona} bonafide, {n_spoof} spoof, "
          f"{len(set(a for a in attacks if a != '-'))} unseen attacks).")

    if args.limit_per_class > 0:
        samples, attacks = balanced_per_class_subset(
            samples, attacks, args.limit_per_class, args.seed
        )
        print(f"SMOKE subset: {len(samples)} utterances "
              f"({args.limit_per_class}/class). NOT the headline number.")

    # ─── Sleep-safe score cache ──────────────────────────────────────────
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path = Path(args.cache) if args.cache else out_path.with_suffix(".scores.npz")

    ids = np.array([u for u, _ in samples])
    labels = np.array([l for _, l in samples], dtype=np.int64)
    attacks_arr = np.array(attacks)

    scores = None
    if cache_path.exists():
        cached = np.load(cache_path, allow_pickle=True)
        # Only trust the cache if it matches THIS exact sample set (order + ids).
        if (len(cached["ids"]) == len(ids)
                and bool(np.all(cached["ids"] == ids))):
            scores = cached["scores"]
            print(f"Loaded cached scores for all {len(scores)} utterances "
                  f"from {cache_path} (skipping recompute).")
        else:
            print(f"Cache {cache_path} does not match this sample set — ignoring.")

    if scores is None:
        print(f"Scoring {len(samples)} eval utterances (full-utterance MEAN, "
              f"same code as the dev headline)…")
        t0 = time.time()
        scores, scored_labels = score_utterances(
            model, feature_engine, audio_dir, samples, device, config,
            progress_every=1000,
        )
        assert bool(np.all(scored_labels == labels)), "label/order mismatch"
        np.savez(cache_path, ids=ids, scores=scores, labels=labels,
                 attacks=attacks_arr)
        print(f"Scored in {time.time() - t0:.0f}s → cached to {cache_path}")

    # ─── Pooled eval EER (the headline) ──────────────────────────────────
    eer, threshold = compute_eer(labels, scores)

    # ─── Per-attack EER (each attack's spoof scores vs the bonafide pool) ─
    bona_mask = labels == 0
    bona_scores = scores[bona_mask]
    per_attack: dict[str, dict] = {}
    for atk in sorted(set(a for a in attacks_arr if a != "-")):
        atk_mask = (attacks_arr == atk) & (labels == 1)
        n_atk = int(atk_mask.sum())
        if n_atk == 0:
            continue
        atk_scores = scores[atk_mask]
        sub_labels = np.r_[np.zeros(len(bona_scores)), np.ones(len(atk_scores))]
        sub_scores = np.r_[bona_scores, atk_scores]
        atk_eer, atk_thr = compute_eer(sub_labels, sub_scores)
        per_attack[atk] = {"eer_pct": round(float(atk_eer), 4),
                           "n_spoof": n_atk,
                           "threshold": round(float(atk_thr), 6)}

    # ─── Report ──────────────────────────────────────────────────────────
    print("\n" + "=" * 64)
    print("  ASVspoof 2019 LA — HELD-OUT EVAL (unseen attacks A07–A19)")
    print("=" * 64)
    print(f"  Utterances scored: {len(samples)} "
          f"({int(bona_mask.sum())} bonafide, {int((~bona_mask).sum())} spoof)")
    print(f"  POOLED EVAL EER:   {eer:.2f}%   (threshold {threshold:.4f})")
    print("-" * 64)
    print("  Per-attack EER (spoof vs shared bonafide pool):")
    for atk, d in per_attack.items():
        print(f"    {atk}:  {d['eer_pct']:6.2f}%   (n={d['n_spoof']})")
    if per_attack:
        worst = max(per_attack.items(), key=lambda kv: kv[1]["eer_pct"])
        best = min(per_attack.items(), key=lambda kv: kv[1]["eer_pct"])
        print("-" * 64)
        print(f"  Hardest attack: {worst[0]} @ {worst[1]['eer_pct']:.2f}%   "
              f"Easiest: {best[0]} @ {best[1]['eer_pct']:.2f}%")
    print("=" * 64)

    summary = {
        "split": "eval",
        "subset": ("full" if args.limit_per_class == 0
                   else f"balanced_{args.limit_per_class}_per_class"),
        "weights": str(args.weights),
        "n_utterances": len(samples),
        "n_bonafide": int(bona_mask.sum()),
        "n_spoof": int((~bona_mask).sum()),
        "pooled_eval_eer_pct": round(float(eer), 4),
        "pooled_threshold": round(float(threshold), 6),
        "scoring": "full_utterance_mean_500ms_windows",
        "note": ("EER on UNSEEN attacks A07–A19; comparable to the dev headline "
                 "because both use backend.train.score_utterances (D3.4/D4.1)."),
        "per_attack_eer": per_attack,
    }
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
