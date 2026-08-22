"""
Regenerate the per-channel feature-normalization constants (DECISION.md D5.1).

WHY THIS SCRIPT EXISTS
    Config.FEATURE_NORM_MEAN / FEATURE_NORM_STD are two hardcoded tuples. Two
    hardcoded tuples with no provenance are exactly the kind of magic constant
    this project has spent five phases deleting. This script is their
    provenance: run it, and it prints the exact lines to paste into config.py.

LEAKAGE SAFETY
    Statistics are computed over the **train** split ONLY. The dev split is
    used for model selection and the eval split is the held-out test set; if
    either contributed to a normalization constant, every downstream number
    would be contaminated. This script refuses any split but train.

WHEN TO RE-RUN
    Any change to the feature front-end invalidates these constants:
    SAMPLE_RATE, N_FFT, HOP_LENGTH, N_MELS, N_LFCC, APPLY_BANDPASS, or the
    preprocess_chunk chain. Re-run, paste, retrain.

USAGE
    venv/bin/python scripts/compute_feature_stats.py \
        --data-dir /Users/apple/Downloads/archive/LA/LA
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import torch
import torchaudio

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.audio import preprocess_chunk          # noqa: E402
from backend.config import Config                   # noqa: E402
from backend.features import TelephonyFeatureFusionEngine  # noqa: E402

PROTOCOL = "ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt"
FLAC_DIR = "ASVspoof2019_LA_train/flac"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, help="ASVspoof 2019 LA root")
    ap.add_argument("--n", type=int, default=3000, help="random crops to sample")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    root = Path(args.data_dir)
    proto = root / PROTOCOL
    if not proto.exists():
        print(f"ERROR: train protocol not found at {proto}", file=sys.stderr)
        return 1

    cfg = Config()

    # IMPORTANT: build the engine with normalization DISABLED, otherwise we
    # would be measuring the statistics of already-normalized features and
    # converge to (0, 1) regardless of the real distribution.
    from dataclasses import replace
    engine = TelephonyFeatureFusionEngine(replace(cfg, APPLY_FEATURE_NORM=False))

    rows = [
        line.split()
        for line in proto.read_text().splitlines()
        if len(line.split()) >= 5
    ]
    rng = random.Random(args.seed)
    rng.shuffle(rows)

    acc, used = [], 0
    for row in rows:
        if used >= args.n:
            break
        path = root / FLAC_DIR / f"{row[1]}.flac"
        if not path.exists():
            continue
        wav, sr = torchaudio.load(str(path))
        wav = wav.mean(0)
        if sr != cfg.SAMPLE_RATE:
            wav = torchaudio.functional.resample(wav, sr, cfg.SAMPLE_RATE)
        n = cfg.CHUNK_SAMPLES
        if wav.numel() < n:
            continue
        start = rng.randrange(0, wav.numel() - n + 1)   # random crop, as in training
        acc.append(engine(preprocess_chunk(wav[start:start + n], cfg)))
        used += 1
        if used % 500 == 0:
            print(f"  …{used}/{args.n}", file=sys.stderr)

    if not acc:
        print("ERROR: no usable audio found", file=sys.stderr)
        return 1

    feats = torch.stack(acc)                    # [N, 2, 64, 32]
    mean = feats.mean(dim=(0, 2, 3))
    std = feats.std(dim=(0, 2, 3))

    print(f"\nsamples: {len(feats)}   shape: {tuple(feats.shape[1:])}   seed: {args.seed}")
    print("\nPaste into backend/config.py §2:\n")
    print(f"    FEATURE_NORM_MEAN: tuple = ({mean[0]:.6f}, {mean[1]:.6f})   # (log-mel, lfcc)")
    print(f"    FEATURE_NORM_STD: tuple = ({std[0]:.6f}, {std[1]:.6f})      # (log-mel, lfcc)")

    z = (feats - mean.view(1, 2, 1, 1)) / std.view(1, 2, 1, 1)
    print("\nverification after normalization (both channels should be ~0 / ~1):")
    print(f"    log-mel  mean={z[:, 0].mean():+.4f}  std={z[:, 0].std():.4f}")
    print(f"    lfcc     mean={z[:, 1].mean():+.4f}  std={z[:, 1].std():.4f}")
    print(f"\nraw channel scale ratio (lfcc/log-mel): {std[1] / std[0]:.1f}x  "
          f"— this is the imbalance D5.1 removes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
