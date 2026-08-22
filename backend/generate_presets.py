"""
Generate demo preset clips for DetectSynth — from REAL speech.

WHY THIS WAS REWRITTEN (DECISION.md D5.6)
    The previous version synthesised two sine tones: a 2900 Hz "formant" wave
    labelled human, and a harmonic stack labelled AI. Neither is speech. Its
    docstring asserted the human preset "Evaluates as GENUINE (score ~0.12)";
    measured, it scored 0.68 — flagged as a threat. So the demo shipped with a
    preset that (a) is not speech, (b) the detector called synthetic, and
    (c) carried a fabricated score in its own documentation.

    A demo built on toy signals proves nothing. Worse, it invites the one
    question you cannot answer: "why does your 'human' sample get flagged?"

WHAT THIS DOES INSTEAD
    Extracts real utterances from ASVspoof 2019 LA and pushes them through the
    SAME telephony chain the live path uses (resample to 8 kHz -> preprocess_chunk:
    mu-law -> RMS -> pre-emphasis), so a preset is distributionally identical to
    what arrives over a WebSocket. Selection is seeded and the chosen utterance
    IDs are recorded, so presets are reproducible and auditable — no cherry-picking.

HONESTY NOTES
    - The spoof preset is drawn from the EVAL split (attacks A07-A19), which the
      model never trained on. Demonstrating detection of an UNSEEN attack is a
      far stronger claim than replaying a training-set attack. This does not
      violate the eval quarantine: the quarantine prevents TRAINING on eval, and
      nothing here trains.
    - Scores are NOT asserted anywhere. Run `verify_engine.py` or score the
      presets directly against the current checkpoint and report what you measure.
    - ASVspoof 2019 is licensed for research use. These clips are redistributed
      here for demonstration only; see the dataset LICENSE before publishing the
      repository publicly.

USAGE
    venv/bin/python backend/generate_presets.py \
        --data-dir /Users/apple/Downloads/archive/LA/LA
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
import torchaudio

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.audio import preprocess_chunk   # noqa: E402
from backend.config import Config            # noqa: E402

OUTPUT_DIR = Path(__file__).parent / "presets"
MIN_DURATION_SEC = 3.0

# D7.10 — presets must be CALL-length, not utterance-length.
#
# The shipped decision layer refuses to commit a verdict until it has seen
# CALL_MIN_SPEECH_CHUNKS (30) chunks of speech, ~15 s. That guard is the fix
# that stopped real callers being accused (D7.9) and is not negotiable.
#
# The old presets were single 3.5-6 s utterances -> 7-12 chunks -> the guard
# never released and EVERY preset displayed GENUINE, including a spoof the
# model scored 0.8034. The demo was showing the guard, not the model.
#
# So a preset is now built by concatenating utterances from ONE speaker (and,
# for spoofs, ONE attack) until the clip is long enough to be a call. That is
# what a call is: a continuous stream from a single source and a single
# synthesiser. It is recorded in the manifest per clip, because a concatenated
# clip is not a raw corpus utterance and must not be presented as one.
TARGET_CALL_SEC = 40.0        # ~80 chunks raw; VAD gates some, leaving >=30
MAX_UTTERANCES_PER_CALL = 24

DEV_PROTO = "ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt"
DEV_FLAC = "ASVspoof2019_LA_dev/flac"
EVAL_PROTO = "ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt"
EVAL_FLAC = "ASVspoof2019_LA_eval/flac"


def parse_protocol(path: Path):
    rows = []
    for line in path.read_text().splitlines():
        p = line.split()
        if len(p) >= 5:
            rows.append({"spk": p[0], "utt": p[1], "attack": p[3], "label": p[4]})
    return rows


def telephony_chain(wav: torch.Tensor, sr: int, config: Config) -> torch.Tensor:
    """Resample to 8 kHz, then apply the SHARED deterministic chain.

    preprocess_chunk expects one chunk, so the clip is processed in
    CHUNK_SAMPLES-sized pieces and re-joined — identical to how the live path
    and the file-upload path treat a stream. Processing the whole clip at once
    would apply RMS normalization globally and produce a distribution the server
    never sees (the granularity-skew fix from Phase 1A).
    """
    if sr != config.SAMPLE_RATE:
        wav = torchaudio.functional.resample(wav, sr, config.SAMPLE_RATE)
    n = config.CHUNK_SAMPLES
    pieces = [preprocess_chunk(wav[s:s + n], config)
              for s in range(0, wav.numel() - n + 1, n)]
    if not pieces:
        raise ValueError("clip shorter than one chunk")
    return torch.cat(pieces)


def pick(rows, flac_dir: Path, want_label: str, config: Config, rng,
         attack: str | None = None):
    """Deterministically pick a sufficiently long clip.

    `attack` restricts to one synthesis method, which is how the easy/hard demo
    variants are produced. Selection within that set is still seeded and
    unbiased — we choose the ATTACK deliberately and the CLIP at random, so no
    individual utterance is cherry-picked for a flattering score.
    """
    candidates = [r for r in rows
                  if r["label"] == want_label
                  and (attack is None or r["attack"] == attack)]
    rng.shuffle(candidates)
    for row in candidates:
        path = flac_dir / f"{row['utt']}.flac"
        if not path.exists():
            continue
        info = torchaudio.info(str(path))
        if info.num_frames / info.sample_rate < MIN_DURATION_SEC:
            continue
        wav, sr = torchaudio.load(str(path))
        return row, wav.mean(0), sr
    raise RuntimeError(f"no usable {want_label} clip found"
                       + (f" for attack {attack}" if attack else ""))


def pick_call(rows, flac_dir: Path, want_label: str, config: Config, rng,
              attack: str | None = None):
    """Build a CALL-length clip from consecutive utterances of one speaker.

    Returns (rows_used, waveform, sample_rate).

    The speaker is chosen at random from those with enough material, then their
    utterances are taken in protocol order. Holding the speaker fixed matters:
    splicing different voices together would make the clip trivially detectable
    as discontinuous and would measure the seam rather than the synthesiser.
    For spoofs the attack is held fixed for the same reason — one call comes
    from one system.
    """
    pool = [r for r in rows
            if r["label"] == want_label
            and (attack is None or r["attack"] == attack)]

    by_speaker: dict[str, list] = {}
    for r in pool:
        by_speaker.setdefault(r["spk"], []).append(r)

    speakers = sorted(by_speaker)
    rng.shuffle(speakers)

    for spk in speakers:
        used, chunks, total_sec, sr0 = [], [], 0.0, None
        for row in by_speaker[spk][:MAX_UTTERANCES_PER_CALL]:
            path = flac_dir / f"{row['utt']}.flac"
            if not path.exists():
                continue
            wav, sr = torchaudio.load(str(path))
            wav = wav.mean(0)
            if sr0 is None:
                sr0 = sr
            elif sr != sr0:
                continue                      # never resample mid-call
            used.append(row)
            chunks.append(wav)
            total_sec += wav.numel() / sr
            if total_sec >= TARGET_CALL_SEC:
                return used, torch.cat(chunks), sr0
    raise RuntimeError(
        f"no speaker had {TARGET_CALL_SEC}s of {want_label} material"
        + (f" for attack {attack}" if attack else ""))


def measured_eer(attack: str) -> float | None:
    """Per-attack eval EER from the committed results artifact, not from memory."""
    for name in ("results/eval_results_d42.json", "results/eval_results.json"):
        p = Path(__file__).resolve().parent.parent / name
        if p.exists():
            data = json.loads(p.read_text())
            entry = data.get("per_attack_eer", {}).get(attack)
            if entry:
                return entry.get("eer_pct")
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, help="ASVspoof 2019 LA root")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    root = Path(args.data_dir)
    config = Config()
    rng = random.Random(args.seed)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = {"seed": args.seed, "sample_rate": config.SAMPLE_RATE,
                "chain": "resample -> preprocess_chunk (per 500ms chunk)",
                "clips": {}}

    # Genuine caller — real bonafide speech from the dev split.
    dev_rows = parse_protocol(root / DEV_PROTO)
    used, wav, sr = pick_call(dev_rows, root / DEV_FLAC, "bonafide", config, rng)
    out = telephony_chain(wav, sr, config)
    torchaudio.save(str(OUTPUT_DIR / "human_caller.wav"),
                    out.unsqueeze(0), config.SAMPLE_RATE)
    manifest["clips"]["human_caller.wav"] = {
        "source": "ASVspoof2019 LA dev",
        "label": "bonafide", "attack": used[0]["attack"],
        "speaker": used[0]["spk"],
        "utterances": [r["utt"] for r in used],
        "construction": (
            f"{len(used)} consecutive utterances from speaker "
            f"{used[0]['spk']} concatenated to reach call length"
        ),
        "duration_sec": round(out.numel() / config.SAMPLE_RATE, 2),
    }
    print(f"  human_caller.wav      <- {len(used)} utts, spk {used[0]['spk']} "
          f"(bonafide, dev), {out.numel() / config.SAMPLE_RATE:.1f}s")

    # Synthetic callers — real spoofs from the EVAL split, i.e. attacks the
    # model never trained on.
    #
    # THREE clips, chosen to span the measured difficulty range rather than one
    # flattering sample. Per-attack EER varies more than 20x across synthesis
    # methods, so a single spoof preset would misrepresent the system in one
    # direction or the other. Showing the hard case deliberately is the stronger
    # demo: "here is one it catches, here is one it struggles with, and I can
    # tell you why" beats a clip that happens to work.
    eval_rows = parse_protocol(root / EVAL_PROTO)
    spoof_targets = [
        ("ai_deepfake_caller.wav", "A13", "default — mid-difficulty"),
        ("ai_deepfake_easy.wav", "A09", "easiest attack in the eval set"),
        ("ai_deepfake_hard.wav", "A10", "one of the two hardest — expect misses"),
    ]
    for filename, attack, why in spoof_targets:
        used, wav, sr = pick_call(eval_rows, root / EVAL_FLAC, "spoof", config,
                                  rng, attack=attack)
        out = telephony_chain(wav, sr, config)
        torchaudio.save(str(OUTPUT_DIR / filename),
                        out.unsqueeze(0), config.SAMPLE_RATE)
        eer = measured_eer(attack)
        manifest["clips"][filename] = {
            "source": "ASVspoof2019 LA eval (UNSEEN attacks A07-A19)",
            "label": "spoof", "attack": attack,
            "speaker": used[0]["spk"],
            "utterances": [r["utt"] for r in used],
            "construction": (
                f"{len(used)} consecutive utterances from speaker "
                f"{used[0]['spk']}, all attack {attack}, concatenated to "
                f"reach call length"
            ),
            "selection_rationale": why,
            "measured_eval_eer_pct_d42": eer,
            "duration_sec": round(out.numel() / config.SAMPLE_RATE, 2),
        }
        eer_str = f"{eer:.2f}% EER" if eer is not None else "EER unknown"
        print(f"  {filename:24s} <- {len(used)} utts, spk {used[0]['spk']}, "
              f"attack {attack}, {out.numel() / config.SAMPLE_RATE:.1f}s "
              f"({eer_str}, {why})")

    (OUTPUT_DIR / "presets_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\n  manifest -> {OUTPUT_DIR / 'presets_manifest.json'}")
    print("  NOTE: no score is asserted for these clips. Measure with the "
          "current checkpoint and report what you observe.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
