"""
D3.3 confirming diagnostic — is the ~27% dev EER caused by the noisy
random-500ms-crop evaluation, or by the representation (8kHz + µ-law)?

This does NOT retrain. It loads the already-trained model and re-scores the
dev set three ways on the SAME utterances, changing only the eval aggregation:

    (a) single random 500ms crop   — reproduces train.py's dev metric
    (b) full-utterance MEAN score  — average over all 500ms windows
    (c) full-utterance MAX  score  — "flag if ANY window looks synthetic"

If (b)/(c) EER ≪ (a) EER  → the random-crop eval was hurting (cheap fix).
If (b)/(c) EER ≈ (a) EER  → confirms the bandwidth/µ-law representation ceiling.

Everything discriminative is reused verbatim from the training code
(preprocess_chunk, TelephonyFeatureFusionEngine, DetectSynthNet, compute_eer),
so the ONLY thing that differs from training's dev pass is the crop→full-utterance
change. No new feature bugs can creep in.

    venv/bin/python diagnose_eval.py --data-dir /path/to/LA/LA [--limit-per-class N]

Held-out discipline: this touches the DEV split only (shared attacks A01–A06).
The eval split (unseen A07–A19) stays quarantined for Phase 4.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchaudio

sys.path.insert(0, str(Path(__file__).resolve().parent))

from backend.audio import preprocess_chunk          # noqa: E402
from backend.config import Config                    # noqa: E402
from backend.features import TelephonyFeatureFusionEngine  # noqa: E402
from backend.model import DetectSynthNet             # noqa: E402
from backend.train import ASVspoofDataset, compute_eer, extract_features_batch  # noqa: E402


def load_utterance_8k(path: Path, config: Config) -> torch.Tensor:
    """Load a FLAC, mono, deterministically resample to config.SAMPLE_RATE (dev path)."""
    waveform, sr = torchaudio.load(str(path))
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != config.SAMPLE_RATE:
        waveform = torchaudio.transforms.Resample(sr, config.SAMPLE_RATE)(waveform)
    return waveform.squeeze(0)  # [N]


def windows_full(waveform: torch.Tensor, config: Config) -> torch.Tensor:
    """Non-overlapping 500ms windows covering the whole utterance → [W, 4000].

    Utterances shorter than one window are zero-padded to a single window.
    A trailing partial (<500ms) tail is zero-padded into a final window so no
    audio is silently dropped.
    """
    n = config.CHUNK_SAMPLES
    total = waveform.shape[0]
    if total < n:
        return torch.nn.functional.pad(waveform, (0, n - total)).unsqueeze(0)
    chunks = []
    start = 0
    while start < total:
        seg = waveform[start:start + n]
        if seg.shape[0] < n:
            seg = torch.nn.functional.pad(seg, (0, n - seg.shape[0]))
        chunks.append(seg)
        start += n
    return torch.stack(chunks)  # [W, 4000]


def random_crop(waveform: torch.Tensor, config: Config) -> torch.Tensor:
    """Single random 500ms crop — reproduces train.py __getitem__ dev behavior."""
    n = config.CHUNK_SAMPLES
    total = waveform.shape[0]
    if total < n:
        return torch.nn.functional.pad(waveform, (0, n - total))
    start = torch.randint(0, total - n + 1, (1,)).item()
    return waveform[start:start + n]


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--weights", default="weights/detect_synth.pth")
    ap.add_argument("--limit-per-class", type=int, default=2548,
                    help="Bonafide+spoof utterances per class (balanced subset). "
                         "Default 2548 = all dev bonafide.")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    config = Config()
    device = torch.device("cpu")

    print(f"Loading model: {args.weights}")
    model = DetectSynthNet(config).to(device).eval()
    state = torch.load(args.weights, map_location=device, weights_only=True)
    model.load_state_dict(state)
    feature_engine = TelephonyFeatureFusionEngine(config).to(device).eval()

    # Parse dev protocol (reuse the training Dataset's parser — augmentor=None).
    ds = ASVspoofDataset(args.data_dir, split="dev", config=config, augmentor=None)

    bona = [s for s in ds.samples if s[1] == 0]
    spoof = [s for s in ds.samples if s[1] == 1]
    rng = np.random.default_rng(args.seed)
    if args.limit_per_class < len(spoof):
        idx = rng.choice(len(spoof), size=args.limit_per_class, replace=False)
        spoof = [spoof[i] for i in sorted(idx)]
    if args.limit_per_class < len(bona):
        idx = rng.choice(len(bona), size=args.limit_per_class, replace=False)
        bona = [bona[i] for i in sorted(idx)]
    subset = bona + spoof
    print(f"Scoring {len(subset)} dev utterances "
          f"({len(bona)} bonafide + {len(spoof)} spoof), balanced.")

    labels: list[int] = []
    s_crop: list[float] = []
    s_mean: list[float] = []
    s_max: list[float] = []

    t0 = time.time()
    for k, (utt_id, label) in enumerate(subset):
        wav = load_utterance_8k(ds.audio_dir / f"{utt_id}.flac", config)

        # (a) single random crop
        crop = preprocess_chunk(random_crop(wav, config), config)
        feats = extract_features_batch(feature_engine, crop.unsqueeze(0).to(device))
        s_crop.append(float(model(feats).squeeze().item()))

        # (b)/(c) full-utterance: score every window, aggregate
        wins = windows_full(wav, config)
        wins = torch.stack([preprocess_chunk(w, config) for w in wins])
        feats = extract_features_batch(feature_engine, wins.to(device))
        win_scores = model(feats).squeeze(1).cpu().numpy()
        s_mean.append(float(win_scores.mean()))
        s_max.append(float(win_scores.max()))

        labels.append(label)
        if (k + 1) % 500 == 0:
            rate = (k + 1) / (time.time() - t0)
            print(f"  {k+1}/{len(subset)}  ({rate:.1f} utt/s, "
                  f"{(len(subset)-k-1)/rate:.0f}s left)")

    labels_arr = np.array(labels)
    eer_crop, _ = compute_eer(labels_arr, np.array(s_crop))
    eer_mean, _ = compute_eer(labels_arr, np.array(s_mean))
    eer_max, _ = compute_eer(labels_arr, np.array(s_max))

    print("\n" + "=" * 60)
    print(f"  Dev subset: {len(subset)} utterances (balanced)")
    print(f"  Elapsed: {time.time() - t0:.0f}s")
    print("-" * 60)
    print(f"  (a) single random 500ms crop   EER = {eer_crop:5.2f}%   [reproduces training's dev metric]")
    print(f"  (b) full-utterance MEAN score  EER = {eer_mean:5.2f}%")
    print(f"  (c) full-utterance MAX  score  EER = {eer_max:5.2f}%")
    print("=" * 60)
    delta = eer_crop - min(eer_mean, eer_max)
    if delta > 5.0:
        print(f"  → Full-utterance scoring helps by {delta:.1f} pts. "
              f"The random-crop eval WAS hurting.")
    else:
        print(f"  → Full-utterance scoring changes EER by only {delta:.1f} pts. "
              f"Confirms the plateau is representation (8kHz/µ-law), not the eval crop.")


if __name__ == "__main__":
    main()
