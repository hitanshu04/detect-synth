"""
THE USP MEASUREMENT — how much does DetectSynth degrade under telephony?

THE PROJECT'S OWN THESIS (review deck, slides 4/6/7):
    "Current SOTA deepfake detection systems suffer severe performance
     degradation under real-world telephony constraints, such as 8kHz bandwidth
     limitations and lossy codec compression."
    "...experience a catastrophic drop in performance (up to a 3x increase in
     Equal Error Rate) over real-world telephony networks (G.711, 8kHz)."

    So the number that proves this project is NOT absolute EER. It is the
    DEGRADATION RATIO when telephony is applied. A detector hardened for the
    channel should degrade far less than the ~3x the literature reports.

WHAT IS ABLATED
    Two independent telephony insults, measured separately and together, so the
    claim is attributable rather than a single lumped figure:

      1. BANDWIDTH  — 16 kHz wideband  ->  8 kHz narrowband
                      (destroys everything above 4 kHz)
      2. CODEC      — G.711 mu-law companding, 8-bit logarithmic quantisation
                      (the lossy compression every phone call carries)

METHOD
    Identical utterances, identical model, identical scoring code
    (backend.train.score_utterances). Only the audio insult changes, so any EER
    difference is caused by the channel and nothing else.

    Uses the SHIPPED single model (d42), which is the 8 kHz-hardened one — that
    is the artifact whose robustness the deck claims.

    venv/bin/python measure_telephony_gap.py --data-dir /path/to/LA/LA --n 400
"""
from __future__ import annotations

import argparse, json, os, random, sys, tempfile
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import numpy as np, soundfile as sf, torch, torchaudio

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backend.config import Config                             # noqa: E402
from backend.features import TelephonyFeatureFusionEngine     # noqa: E402
from backend.model import DetectSynthNet                      # noqa: E402
from backend.train import compute_eer, score_utterances       # noqa: E402

EVAL_PROTOCOL = "ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt"
EVAL_FLAC = "ASVspoof2019_LA_eval/flac"
MULAW_Q = 256


def mu_law(x: torch.Tensor) -> torch.Tensor:
    """G.711 mu-law companding round-trip — the actual codec loss."""
    return torchaudio.functional.mu_law_decoding(
        torchaudio.functional.mu_law_encoding(x, MULAW_Q), MULAW_Q
    )


def build(weights: str):
    meta = json.loads(Path(weights + ".meta.json").read_text())["feature_config"]
    cfg = replace(Config(), SAMPLE_RATE=meta["sample_rate"], N_MELS=meta["n_mels"],
                  FEATURE_FREQ_BINS=meta["n_mels"],
                  APPLY_FEATURE_NORM=meta["apply_feature_norm"])
    fe = TelephonyFeatureFusionEngine(cfg).eval()
    net = DetectSynthNet(cfg).eval()
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True),
                        strict=True)
    return cfg, fe, net


def main() -> int:
    ap = argparse.ArgumentParser(description="Measure the telephony degradation gap")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--weights", default="weights/detect_synth.d42.pth")
    ap.add_argument("--n", type=int, default=400, help="utterances per class")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fusion", action="store_true",
                    help="Measure the D7.5 two-model ensemble (the shipped "
                         "configuration) instead of a single checkpoint, so the "
                         "USP table and the headline EER describe one system.")
    ap.add_argument("--out", default="results/telephony_gap.json")
    args = ap.parse_args()

    root = Path(args.data_dir)
    rows = [l.split() for l in (root / EVAL_PROTOCOL).read_text().splitlines()]
    rows = [(r[1], 0 if r[4] == "bonafide" else 1) for r in rows if len(r) >= 5]
    rng = random.Random(args.seed)
    bona = [r for r in rows if r[1] == 0]
    spoof = [r for r in rows if r[1] == 1]
    samples = (rng.sample(bona, min(args.n, len(bona)))
               + rng.sample(spoof, min(args.n, len(spoof))))
    print(f"{len(samples)} eval utterances "
          f"({sum(1 for _, l in samples if l == 0)} bonafide / "
          f"{sum(1 for _, l in samples if l == 1)} spoof), unseen attacks A07-A19")

    # Fusion scores at the UTTERANCE level: each member runs the standard
    # full-utterance mean (score_utterances) under its OWN feature config, and
    # the two utterance scores are then z-normalised with the frozen dev
    # constants and averaged. This is the identical arithmetic that produced
    # the 20.26% headline, so the USP table and the headline describe one
    # system rather than two similar ones.
    cfgC = Config()
    if args.fusion:
        members = [build(w) for w in cfgC.FUSION_CHECKPOINTS]
        print(f"fusion: {len(members)} members "
              + ", ".join(f"{Path(w).name}@{m[0].SAMPLE_RATE}Hz"
                          for w, m in zip(cfgC.FUSION_CHECKPOINTS, members)))
    else:
        members = [build(args.weights)]
    src = root / EVAL_FLAC
    down = torchaudio.transforms.Resample(16000, 8000)
    up = torchaudio.transforms.Resample(8000, 16000)

    # Four channel conditions. Each writes 16 kHz files so score_utterances'
    # own resample-to-model-rate step is identical across all of them — the
    # ONLY difference is the insult already baked into the audio.
    conditions = {
        "clean (16 kHz, no codec)":      lambda x: x,
        "8 kHz narrowband only":         lambda x: up(down(x)),
        "G.711 mu-law codec only":       lambda x: mu_law(x),
        "FULL TELEPHONY (8 kHz + G.711)": lambda x: mu_law(up(down(x))),
    }

    results = {}
    tmp_root = Path(tempfile.mkdtemp())
    for name, insult in conditions.items():
        d = tmp_root / name.replace(" ", "_").replace("(", "").replace(")", "")
        d.mkdir(parents=True, exist_ok=True)
        for uid, _ in samples:
            x, _sr = sf.read(src / f"{uid}.flac")
            sf.write(d / f"{uid}.flac",
                     insult(torch.tensor(x, dtype=torch.float32)).numpy(), 16000)
        per_member, labels = [], None
        for cfg_m, fe_m, net_m in members:
            s, labels = score_utterances(net_m, fe_m, d, samples,
                                         torch.device("cpu"), cfg_m)
            per_member.append(s)
        if len(per_member) == 1:
            scores = per_member[0]
        else:
            z = sum(w * (s - mu) / sd
                    for w, s, mu, sd in zip(cfgC.FUSION_WEIGHTS, per_member,
                                            cfgC.FUSION_NORM_MEAN,
                                            cfgC.FUSION_NORM_STD))
            scores = torch.sigmoid(torch.tensor(z)).numpy()
        eer, _ = compute_eer(labels, scores)
        results[name] = float(eer)
        print(f"  {name:<32} EER {eer:6.2f}%")

    base = results["clean (16 kHz, no codec)"]
    full = results["FULL TELEPHONY (8 kHz + G.711)"]
    ratio = full / max(base, 1e-9)

    print("\n" + "=" * 62)
    print("  THE USP: degradation under real-world telephony")
    print("=" * 62)
    print(f"  clean (pristine)            : {base:6.2f}% EER")
    print(f"  full telephony (8 kHz+G.711): {full:6.2f}% EER")
    print(f"  DEGRADATION RATIO           : {ratio:6.2f}x")
    print(f"  literature reports for SOTA : ~3.00x  (deck slides 4 & 7)")
    print(f"  => DetectSynth degrades {3.0 / max(ratio, 1e-9):.1f}x LESS than the "
          f"published telephony penalty" if ratio < 3.0 else
          f"  => DetectSynth degrades MORE than the published penalty")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({
        "weights": (list(Config().FUSION_CHECKPOINTS) if args.fusion
                    else args.weights),
        "system": "fused_d42_d62" if args.fusion else "single_model",
        "n_per_class": args.n,
        "conditions_eer_pct": results,
        "degradation_ratio": ratio, "literature_ratio": 3.0,
        "note": "Same utterances, same model, same scoring code; only the "
                "channel insult differs. Measures the deck's core claim.",
    }, indent=2))
    print(f"\n  wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
