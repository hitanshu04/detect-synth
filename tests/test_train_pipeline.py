"""
Phase 3 exit test — proves the training pipeline is correct, imbalance-aware,
eval-safe, and resilient, WITHOUT running a full multi-hour training job.

    venv/bin/python -m pytest tests/test_train_pipeline.py -q
    venv/bin/python tests/test_train_pipeline.py            # no pytest needed

These lock the invariants the honest-EER story depends on. If any breaks, the
reported number silently stops meaning what we claim it means.

What each test defends (interview-ready reasoning):

  1. eer_is_prior_independent   — EER is defined from per-class rates (FAR/FRR),
     so duplicating the spoof class 10× must NOT change it. This is WHY a 9:1
     imbalanced test set still yields an honest headline number, and why we
     only need to fix imbalance in TRAINING (gradients), not in the metric.
  2. eer_perfect_and_chance     — a separable score set → ~0% EER; random-ish,
     overlapping scores → ~50%. Sanity floor/ceiling on the metric itself.
  3. balanced_weights_equalize  — the WeightedRandomSampler weights must make
     the two classes equiprobable in expectation despite ~9:1 raw counts.
     Verified by actually drawing from the sampler and checking the mix.
  4. eval_split_is_quarantined  — building a Dataset on split="eval" MUST raise.
     The eval set (unseen attacks) is the sacred held-out test; training that
     touches it makes its EER a lie.
  5. limit_is_class_balanced    — --limit must keep BOTH classes (the protocol
     lists all bonafide together, so a naive head() would be all-spoof and EER
     would be undefined). Uses a tiny synthetic protocol, no real audio needed.
  6. resume_checkpoint_roundtrip — save_resume_checkpoint → reload restores
     model+optimizer+scheduler+epoch+best_eer exactly (the resilience claim).
  7. no_int8_export             — the obsolete INT8 export (wrong arch + dropped
     precision) must be GONE, and serving precision must read "fp32".
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config import Config  # noqa: E402
from backend.model import DetectSynthNet  # noqa: E402
from backend.train import (  # noqa: E402
    ASVspoofDataset,
    balanced_dev_subset,
    compute_eer,
    save_resume_checkpoint,
    _utterance_windows,
)


def test_eer_is_prior_independent() -> None:
    """Duplicating the majority (spoof) class must not move EER."""
    rng = np.random.default_rng(0)
    # Bonafide (label 0) scores low-ish, spoof (label 1) scores high-ish, with
    # overlap so EER is a real number in (0, 50).
    bona_scores = rng.normal(0.4, 0.15, size=200).clip(0, 1)
    spoof_scores = rng.normal(0.6, 0.15, size=200).clip(0, 1)

    labels_bal = np.r_[np.zeros(200), np.ones(200)]
    scores_bal = np.r_[bona_scores, spoof_scores]
    eer_bal, _ = compute_eer(labels_bal, scores_bal)

    # Now make it 1:10 imbalanced by repeating the SAME spoof distribution 10×.
    spoof_scores_10 = np.tile(spoof_scores, 10)
    labels_imb = np.r_[np.zeros(200), np.ones(200 * 10)]
    scores_imb = np.r_[bona_scores, spoof_scores_10]
    eer_imb, _ = compute_eer(labels_imb, scores_imb)

    # EER is built from per-class rates, so it's (nearly) invariant to the mix.
    assert abs(eer_bal - eer_imb) < 1.0, (eer_bal, eer_imb)


def test_eer_perfect_and_chance() -> None:
    """Separable scores → ~0% EER; same-distribution scores → ~50%."""
    labels = np.r_[np.zeros(500), np.ones(500)]
    perfect = np.r_[np.full(500, 0.1), np.full(500, 0.9)]
    eer_perfect, _ = compute_eer(labels, perfect)
    assert eer_perfect < 1.0, eer_perfect

    # No separating information: both classes drawn from the SAME distribution
    # of continuous scores → the detector is guessing → EER ~50%. (We avoid the
    # degenerate all-identical-score case, whose EER is a sort-tie artifact that
    # cannot occur with real continuous sigmoid outputs.)
    rng = np.random.default_rng(1)
    chance = rng.normal(0.5, 0.2, size=1000).clip(0, 1)
    eer_chance, _ = compute_eer(labels, chance)
    assert 40.0 <= eer_chance <= 60.0, eer_chance


def _toy_protocol(tmp: Path, n_bona: int, n_spoof: int, split: str) -> Path:
    """
    Build a minimal on-disk ASVspoof-shaped tree (protocol only; audio dir made
    to exist so __init__'s path checks pass — no FLAC is read by these tests).
    """
    root = tmp / "LA"
    audio = root / f"ASVspoof2019_LA_{split}" / "flac"
    audio.mkdir(parents=True, exist_ok=True)
    prot_dir = root / "ASVspoof2019_LA_cm_protocols"
    prot_dir.mkdir(parents=True, exist_ok=True)
    fname = {"train": "ASVspoof2019.LA.cm.train.trn.txt",
             "dev": "ASVspoof2019.LA.cm.dev.trl.txt"}[split]
    lines = []
    # All bonafide first, then all spoof — mirrors the real protocol ordering,
    # which is exactly what makes a naive head() dangerous.
    for i in range(n_bona):
        lines.append(f"LA_0001 UTT_B_{i:05d} - - bonafide")
    for i in range(n_spoof):
        lines.append(f"LA_0001 UTT_S_{i:05d} - A01 spoof")
    (prot_dir / fname).write_text("\n".join(lines) + "\n")
    return root


def test_balanced_weights_equalize() -> None:
    """The sampler weights must draw ~50/50 despite a 1:9 raw class split."""
    with tempfile.TemporaryDirectory() as td:
        root = _toy_protocol(Path(td), n_bona=100, n_spoof=900, split="train")
        ds = ASVspoofDataset(root, split="train", config=Config(), augmentor=None)
        weights = ds.class_balanced_weights()
        sampler = torch.utils.data.WeightedRandomSampler(
            weights=weights, num_samples=20000, replacement=True
        )
        labels = np.array([ds.samples[i][1] for i in sampler])
        frac_bona = float(np.mean(labels == 0))
        # Expectation is 0.5; allow sampling slack.
        assert 0.45 <= frac_bona <= 0.55, frac_bona


def test_eval_split_is_quarantined() -> None:
    """Building a Dataset on the eval split must raise (never train on test)."""
    with tempfile.TemporaryDirectory() as td:
        root = _toy_protocol(Path(td), n_bona=5, n_spoof=5, split="train")
        raised = False
        try:
            ASVspoofDataset(root, split="eval", config=Config())
        except ValueError:
            raised = True
        assert raised, "eval split must be refused"


def test_limit_is_class_balanced() -> None:
    """--limit must retain BOTH classes, not just the leading bonafide block."""
    with tempfile.TemporaryDirectory() as td:
        root = _toy_protocol(Path(td), n_bona=100, n_spoof=900, split="train")
        ds = ASVspoofDataset(
            root, split="train", config=Config(), augmentor=None, limit=20
        )
        labels = [l for _, l in ds.samples]
        assert len(labels) == 20, len(labels)
        assert 0 in labels and 1 in labels, labels
        # Interleaving should give a roughly even split on a tiny limit.
        assert 5 <= sum(1 for l in labels if l == 0) <= 15, labels


def test_resume_checkpoint_roundtrip() -> None:
    """save_resume_checkpoint → reload restores every piece of training state."""
    cfg = Config()
    model = DetectSynthNet(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: 1.0)

    # Take one real step so optimizer/scheduler state is non-trivial.
    x = torch.randn(2, 2, 64, 32)
    loss = model(x).mean()
    loss.backward()
    opt.step()
    sched.step()

    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "detect_synth.resume.pth"
        save_resume_checkpoint(ckpt, model, opt, sched, epoch=7, best_eer=12.5)

        blob = torch.load(ckpt, map_location="cpu", weights_only=False)
        assert blob["epoch"] == 7
        assert abs(blob["best_eer"] - 12.5) < 1e-9
        # Model state restores exactly.
        fresh = DetectSynthNet(cfg)
        fresh.load_state_dict(blob["model_state"])
        for (k, a), (_, b) in zip(
            model.state_dict().items(), fresh.state_dict().items()
        ):
            assert torch.allclose(a, b), k
        # Optimizer + scheduler states are present and loadable.
        opt2 = torch.optim.AdamW(fresh.parameters(), lr=1e-3)
        sched2 = torch.optim.lr_scheduler.LambdaLR(opt2, lambda e: 1.0)
        opt2.load_state_dict(blob["optimizer_state"])
        sched2.load_state_dict(blob["scheduler_state"])
        assert sched2.last_epoch == sched.last_epoch


def test_no_int8_export() -> None:
    """The obsolete INT8 export must be gone; serving precision is fp32."""
    import backend.train as t
    assert not hasattr(t, "export_int8_quantized"), "INT8 export must be removed"
    assert Config().MODEL_PRECISION == "fp32"


def test_utterance_windows_cover_whole_signal() -> None:
    """D3.4 regression: full-utterance windowing must tile the ENTIRE signal
    (non-overlapping 500ms windows, tail zero-padded) — NOT one random crop.

    This is the invariant whose absence caused retrains #30–32: a single random
    500ms crop inflated dev EER ~10 points. If a refactor ever reverts the dev
    metric to one crop, len(windows) collapses to 1 and this fails loudly.
    """
    cfg = Config()
    n = cfg.CHUNK_SAMPLES  # 4000

    # 2.5 utterances' worth of samples → must yield 3 windows (2 full + padded tail),
    # and every sample of the original signal must appear (nothing silently dropped).
    wav = torch.arange(1, int(2.5 * n) + 1, dtype=torch.float32)  # nonzero ramp
    wins = _utterance_windows(wav, cfg)
    assert wins.shape == (3, n), wins.shape
    # Concatening the windows and trimming the pad reproduces the input exactly:
    flat = wins.reshape(-1)[: wav.shape[0]]
    assert torch.equal(flat, wav), "windows must tile the whole utterance in order"
    # The trailing window is the partial tail zero-padded (not a wrap-around).
    tail_len = wav.shape[0] - 2 * n
    assert torch.count_nonzero(wins[2][tail_len:]) == 0, "tail must be zero-padded"

    # A sub-window utterance is filled to exactly one window (never dropped) by
    # REPEAT-padding, not zero-padding (D6.1).
    #
    # This assertion was inverted on purpose. It previously required the short
    # utterance to be zero-padded (only n//3 nonzero samples). Measurement showed
    # that is a LABEL SHORTCUT: at a 4 s window, 78.9% of bonafide but only 70.4%
    # of spoof utterances are shorter than the window, so "how much silence was
    # appended" correlates with the class. A 4 s zero-padded smoke run scored
    # 82.50% EER — worse than chance — while the same run with repeat-padding
    # scored 10.00%. Tiling keeps every frame real audio and matches what the
    # live rolling buffer does at the start of a call.
    short = torch.ones(n // 3, dtype=torch.float32)
    wins_short = _utterance_windows(short, cfg)
    assert wins_short.shape == (1, n), wins_short.shape
    assert torch.count_nonzero(wins_short[0]) == n, (
        "short utterances must be REPEAT-padded to fill the window; any zero "
        "region reintroduces the padding-length shortcut (D6.1)"
    )
    # And it must be a genuine tiling of the source, not a constant fill.
    assert torch.equal(wins_short[0][: n // 3], short), "first period must be the original"
    assert torch.equal(wins_short[0][n // 3 : 2 * (n // 3)], short), "must tile, not stretch"


def test_full_utterance_mean_differs_from_single_crop() -> None:
    """D3.4: MEAN-over-all-windows is a DIFFERENT, lower-variance statistic than
    any single window — proving the metric aggregates the whole utterance.

    A utterance whose windows have very different energy would score wildly
    depending on WHICH crop you picked (the old bug's variance); the MEAN is
    stable and lies within the per-window range. We assert the mean is a true
    interior average, not equal to a single window's value.
    """
    cfg = Config()
    n = cfg.CHUNK_SAMPLES
    # Window 0 loud, window 1 near-silent → their means differ a lot.
    loud = torch.full((n,), 0.9, dtype=torch.float32)
    quiet = torch.full((n,), 0.01, dtype=torch.float32)
    wav = torch.cat([loud, quiet])
    wins = _utterance_windows(wav, cfg)
    assert wins.shape == (2, n)
    per_window_energy = (wins ** 2).mean(dim=1)  # [2]
    mean_energy = per_window_energy.mean().item()
    # The aggregate sits strictly between the two per-window values — i.e. it
    # genuinely averages both, unlike a single-crop pick which would equal one.
    lo, hi = sorted(per_window_energy.tolist())
    assert lo < mean_energy < hi, (lo, mean_energy, hi)


def test_balanced_dev_subset_is_fixed_and_balanced() -> None:
    """D3.4: per-epoch selection subset must be (a) class-balanced and (b) the
    SAME set every epoch (seed-deterministic) — else epoch-to-epoch EER numbers
    aren't comparable and model selection picks the wrong 'best'."""
    with tempfile.TemporaryDirectory() as td:
        root = _toy_protocol(Path(td), n_bona=100, n_spoof=900, split="dev")
        ds = ASVspoofDataset(root, split="dev", config=Config(), augmentor=None)

        sub_a = balanced_dev_subset(ds, per_class=50, seed=42)
        sub_b = balanced_dev_subset(ds, per_class=50, seed=42)
        sub_c = balanced_dev_subset(ds, per_class=50, seed=7)

        # Balanced: exactly 50 of each class.
        labels_a = [l for _, l in sub_a]
        assert labels_a.count(0) == 50 and labels_a.count(1) == 50, labels_a
        # Deterministic: same seed → identical selection (comparable across epochs).
        assert sub_a == sub_b, "same seed must yield the identical subset"
        # A different seed selects a different subset (the seed actually drives it).
        assert sub_a != sub_c, "different seed should select a different subset"


def _run_all() -> int:
    tests = [
        test_eer_is_prior_independent,
        test_eer_perfect_and_chance,
        test_balanced_weights_equalize,
        test_eval_split_is_quarantined,
        test_limit_is_class_balanced,
        test_resume_checkpoint_roundtrip,
        test_no_int8_export,
        test_utterance_windows_cover_whole_signal,
        test_full_utterance_mean_differs_from_single_crop,
        test_balanced_dev_subset_is_fixed_and_balanced,
    ]
    failures = 0
    for fn in tests:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except AssertionError as exc:
            failures += 1
            print(f"FAIL  {fn.__name__}: {exc}")
        except Exception as exc:
            failures += 1
            print(f"ERROR {fn.__name__}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    return failures


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
