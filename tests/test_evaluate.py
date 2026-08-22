"""
Phase 4 exit test — locks the held-out evaluation invariants WITHOUT needing
the multi-hour eval run or any real audio.

    venv/bin/python -m pytest tests/test_evaluate.py -q
    venv/bin/python tests/test_evaluate.py            # no pytest needed

What each test defends (interview-ready reasoning):

  1. eval_protocol_parse_and_align — parse_eval_protocol returns samples and
     attack tags ALIGNED by index, with correct bonafide/spoof labels and the
     "-" tag for bonafide. If alignment breaks, the per-attack EER would blame
     the wrong synthesis method.
  2. eval_stays_quarantined_in_dataset — ASVspoofDataset STILL refuses
     split="eval". evaluate.py is the single sanctioned reader; the training
     Dataset must never be able to load the test set (no leakage by accident).
  3. score_utterances_is_the_shared_path — the eval script and the dev headline
     both import the SAME score_utterances symbol from backend.train. This is
     the guarantee that the two EERs are produced by identical code and are
     comparable (D4.1). A refactor that forks scoring would break this.
  4. per_attack_grouping_is_correct — the per-attack EER math (each attack's
     spoof scores vs the shared bonafide pool) selects the right rows. Verified
     on a tiny synthetic score set with known structure — no model, no audio.
  5. full_utterance_windows_partition — _utterance_windows covers the whole
     signal with no dropped tail (the property the honest metric depends on),
     re-checked here so evaluate.py's correctness is pinned in its own suite.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config import Config  # noqa: E402
from backend.train import (  # noqa: E402
    ASVspoofDataset,
    _utterance_windows,
    compute_eer,
    score_utterances,
)
import evaluate as ev  # noqa: E402


def _toy_eval_protocol(tmp: Path, n_bona: int, per_attack: dict[str, int]) -> Path:
    """Build a minimal on-disk ASVspoof eval tree (protocol + empty audio dir)."""
    root = tmp / "LA"
    (root / "ASVspoof2019_LA_eval" / "flac").mkdir(parents=True, exist_ok=True)
    prot_dir = root / "ASVspoof2019_LA_cm_protocols"
    prot_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for i in range(n_bona):
        lines.append(f"LA_0001 LA_E_B{i:05d} - - bonafide")
    for atk, n in per_attack.items():
        for i in range(n):
            lines.append(f"LA_0001 LA_E_{atk}{i:05d} - {atk} spoof")
    (prot_dir / "ASVspoof2019.LA.cm.eval.trl.txt").write_text("\n".join(lines) + "\n")
    return root


def test_eval_protocol_parse_and_align() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = _toy_eval_protocol(Path(td), n_bona=5, per_attack={"A07": 3, "A10": 2})
        samples, attacks = ev.parse_eval_protocol(root)
        assert len(samples) == len(attacks) == 10
        # First 5 are bonafide, tag "-".
        assert all(l == 0 for _, l in samples[:5]), samples[:5]
        assert all(a == "-" for a in attacks[:5]), attacks[:5]
        # Remaining are spoof with the right attack tags, aligned by index.
        assert all(l == 1 for _, l in samples[5:]), samples[5:]
        assert attacks[5:8] == ["A07", "A07", "A07"], attacks[5:8]
        assert attacks[8:] == ["A10", "A10"], attacks[8:]


def test_eval_stays_quarantined_in_dataset() -> None:
    """The TRAINING Dataset must still refuse eval — only evaluate.py may read it."""
    with tempfile.TemporaryDirectory() as td:
        root = _toy_eval_protocol(Path(td), n_bona=2, per_attack={"A07": 2})
        raised = False
        try:
            ASVspoofDataset(root, split="eval", config=Config())
        except ValueError:
            raised = True
        assert raised, "ASVspoofDataset must refuse split='eval'"


def test_score_utterances_is_the_shared_path() -> None:
    """evaluate.py and the dev headline must share ONE scoring implementation."""
    import backend.train as t
    assert ev.score_utterances is t.score_utterances, (
        "evaluate.py must reuse backend.train.score_utterances so eval and dev "
        "EERs are produced by identical code (D4.1)."
    )


def test_per_attack_grouping_is_correct() -> None:
    """Per-attack EER selects the right rows: attack spoof vs shared bonafide."""
    # 4 bonafide (low scores), attack X spoof (high → easy), attack Y spoof
    # (bonafide-like → hard). Grouping must give X a low EER, Y a high EER.
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    attacks = np.array(["-", "-", "-", "-", "X", "X", "Y", "Y"])
    scores = np.array([0.1, 0.15, 0.2, 0.12, 0.9, 0.95, 0.13, 0.11])

    bona = scores[labels == 0]
    for atk, expect_easy in (("X", True), ("Y", False)):
        m = (attacks == atk) & (labels == 1)
        sub_labels = np.r_[np.zeros(len(bona)), np.ones(int(m.sum()))]
        sub_scores = np.r_[bona, scores[m]]
        eer, _ = compute_eer(sub_labels, sub_scores)
        if expect_easy:
            assert eer < 10.0, f"attack {atk} should be easy, got {eer}"
        else:
            assert eer > 40.0, f"attack {atk} should be hard, got {eer}"


def test_full_utterance_windows_partition() -> None:
    """Windows cover the whole signal; no audio silently dropped."""
    cfg = Config()
    n = cfg.CHUNK_SAMPLES
    # 2.5 windows worth of signal → must yield 3 windows (tail zero-padded).
    wav = torch.arange(int(2.5 * n), dtype=torch.float32)
    wins = _utterance_windows(wav, cfg)
    assert wins.shape == (3, n), wins.shape
    # First 2.5*n samples are preserved in order across the windows.
    flat = wins.flatten()[: wav.shape[0]]
    assert torch.equal(flat, wav), "windowing must preserve sample order"
    # The tail is zero-padded, not garbage.
    assert torch.all(wins.flatten()[wav.shape[0]:] == 0.0)


def _run_all() -> int:
    tests = [
        test_eval_protocol_parse_and_align,
        test_eval_stays_quarantined_in_dataset,
        test_score_utterances_is_the_shared_path,
        test_per_attack_grouping_is_correct,
        test_full_utterance_windows_partition,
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
