#!/usr/bin/env python3
"""
Behavioural baseline — pin what the system currently DOES, so a future change
cannot move it silently.

WHY THIS EXISTS.

tests/ holds 151 assertions across 17 suites, and every one of them is
dataset-free by design so CI can run without ASVspoof. That makes them
excellent at structure — fusion loads, the ladder stays monotonic, the rate
limiter blocks — and blind to behaviour. Not one of them asserts that
speech.mp3 still comes out SUSPICIOUS at 0.2543.

That gap is not hypothetical. Every serious defect this project has had passed
the test suite at the time it was introduced: the train/serve preprocessing
skew, the file-vs-live verdict divergence, the Grad-CAM threshold left on the
single-model scale after fusion compressed it. Structure held; behaviour moved.

So: capture the exact verdicts and per-chunk scores now, re-verify later.

    python scripts/behaviour_baseline.py --capture     # record current state
    python scripts/behaviour_baseline.py --check       # compare against it

`--check` exits non-zero on drift, so it can gate a change.

CONFIG DRIFT IS REPORTED SEPARATELY FROM BEHAVIOUR DRIFT. Switching
CHANNEL_PROFILE legitimately moves every verdict; that is an intended change,
not a regression. Conflating the two would make this tool noisy, and a noisy
check is one people learn to ignore. The config snapshot is compared first and
reported on its own.

Inference is deterministic on this stack — verified byte-identical across
repeated runs — so the tolerance exists only to absorb library-version noise
across machines, not run-to-run variance.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
from typing import Any, Optional

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

API = os.environ.get("DETECTSYNTH_API", "http://127.0.0.1:8000")
WS = os.environ.get("DETECTSYNTH_WS", "ws://127.0.0.1:8000/ws/v1/firewall")
BASELINE = os.path.join(REPO, "results", "behaviour_baseline.json")
TOLERANCE = 1e-6


# ─── fixtures ─────────────────────────────────────────────────────
# Discovered, not hardcoded: a fresh clone may not have the audio (both
# demo_recordings/ and backend/presets/ are excluded from git for privacy and
# licensing). Missing fixtures are SKIPPED and named in the report, never
# treated as failures — otherwise this tool would be unrunnable for anyone but
# its author.

def discover_fixtures(extra: list[str]) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    for folder in ("demo_recordings/real", "demo_recordings/fake", "backend/presets"):
        d = os.path.join(REPO, folder)
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            if name.lower().endswith((".wav", ".mp3", ".m4a", ".flac", ".ogg")):
                found.append((f"{folder}/{name}", os.path.join(d, name)))
    for p in extra:
        if os.path.isfile(p):
            found.append((os.path.basename(p), os.path.abspath(p)))
    return found


# ─── capture ──────────────────────────────────────────────────────

def _curl_json(args: list[str]) -> Optional[dict]:
    out = subprocess.run(args, capture_output=True, text=True).stdout
    try:
        return json.loads(out)
    except Exception:
        return None


def snapshot_config() -> dict:
    cfg = _curl_json(["curl", "-s", f"{API}/config"]) or {}
    health = _curl_json(["curl", "-s", f"{API}/health"]) or {}
    return {
        "channel_profile": cfg.get("channel_profile"),
        "call_thresholds": cfg.get("call_thresholds"),
        "sample_rate": cfg.get("sample_rate"),
        "chunk_samples": cfg.get("chunk_samples"),
        "scoring_mode": health.get("scoring_mode") or cfg.get("scoring_mode"),
    }


def probe_upload(path: str) -> Optional[dict]:
    d = _curl_json(["curl", "-s", "-X", "POST", f"{API}/api/v1/analyze",
                    "-F", f"file=@{path}"])
    if not d or "classification" not in d:
        return None
    c, ev = d["classification"], d.get("call_evidence", {})
    regions = d.get("explainability", {}).get("gradcam_regions", []) or []
    return {
        "verdict": c["verdict"],
        "alert_level": c["alert_level"],
        "call_mean": ev.get("mean_score"),
        "max_score": c["max_score"],
        "median_score": c["median_score"],
        "total_chunks": d["total_chunks"],
        "speech_chunks": ev.get("speech_chunks"),
        "gradcam_regions": [
            {"chunk_index": r["chunk_index"], "score": r["score"]} for r in regions
        ],
        "chunk_scores": [c2["raw_score"] for c2 in d["chunks"]],
    }


async def probe_stream(path: str) -> Optional[dict]:
    """Drive the WebSocket with the same audio, decoded by the SERVER'S own
    decoder. Using a different decoder here produced a phantom 5-second
    divergence between the two paths earlier in this project; the resampler,
    not the engine, was the difference."""
    try:
        import torch
        import torchaudio
        import websockets
        from backend.main import decode_audio_bytes
    except Exception as exc:
        return {"error": f"stream probe unavailable: {type(exc).__name__}: {exc}"}

    cfg = _curl_json(["curl", "-s", f"{API}/config"]) or {}
    rate = int(cfg.get("sample_rate") or 16000)
    n = int(cfg.get("chunk_samples") or 8000)

    with open(path, "rb") as fh:
        wav, sr = decode_audio_bytes(fh.read(), os.path.basename(path))
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    wav = wav.squeeze(0)
    if sr != rate:
        wav = torchaudio.transforms.Resample(sr, rate)(wav)
    pcm = (wav.clamp(-1, 1) * 32767).to(torch.int16).numpy()

    scores: list[float] = []
    last: dict[str, Any] = {}
    async with websockets.connect(WS, max_size=None) as ws:
        for i in range(len(pcm) // n):
            await ws.send(pcm[i * n:(i + 1) * n].tobytes())
            r = json.loads(await ws.recv())
            scores.append(r["classification"]["raw_score"])
            last = r
    if not last:
        return None
    ev = last.get("call_evidence", {})
    regions = last.get("explainability", {}).get("gradcam_regions", []) or []
    return {
        "verdict": last["classification"]["verdict"],
        "call_mean": ev.get("mean_score"),
        "speech_chunks": ev.get("speech_chunks"),
        "total_chunks": len(scores),
        "gradcam_regions": [
            {"chunk_index": r["chunk_index"], "score": r["score"]} for r in regions
        ],
        "chunk_scores": scores,
    }


def capture(fixtures: list[tuple[str, str]], with_stream: bool) -> dict:
    out: dict[str, Any] = {
        "_note": "Behavioural baseline. Regenerate with --capture only when a "
                 "change to behaviour is INTENDED and reviewed.",
        "config": snapshot_config(),
        "fixtures": {},
        "skipped": [],
    }
    for label, path in fixtures:
        up = probe_upload(path)
        if up is None:
            out["skipped"].append(f"{label} (upload probe failed)")
            continue
        entry: dict[str, Any] = {"upload": up}
        if with_stream:
            st = asyncio.run(probe_stream(path))
            if st:
                entry["stream"] = st
        out["fixtures"][label] = entry
        print(f"  captured  {label:42} {up['verdict']}")
    out["path_parity"] = path_parity(out)
    return out


# ─── path parity ──────────────────────────────────────────────────
# D8.6 — THE BLIND SPOT THIS TOOL HAD.
#
# compare() checks old-upload against new-upload and old-stream against
# new-stream. It never checked upload against stream IN THE SAME RUN. So two
# paths could agree with their own history perfectly while disagreeing with
# each other, and this tool would print IDENTICAL.
#
# That is not hypothetical: three Sarvam fixtures stored GENUINE from the live
# path while the file path stored INSUFFICIENT_EVIDENCE, and 17 suites plus
# this baseline both passed. D7.10 is the invariant that the two paths cannot
# disagree; nothing was actually testing it end to end.
#
# Divergence is reported against the divergences the baseline already
# recorded, for the same reason config drift is reported separately from
# behaviour drift: one fixture (a call whose mean sits three thousandths above
# the threshold) diverges BY DESIGN, because streaming applies escalation
# hysteresis and batch sees the whole call at once. Failing on a known,
# accepted difference would make this noisy, and a noisy check is one people
# learn to ignore. What must fail is a NEW divergence.

def path_parity(cap: dict) -> dict:
    """{fixture: {"upload": verdict, "stream": verdict}} for fixtures that ran
    through both paths."""
    out: dict[str, dict] = {}
    for label, entry in cap.get("fixtures", {}).items():
        u, st = entry.get("upload"), entry.get("stream")
        if not u or not st or "verdict" not in u or "verdict" not in st:
            continue
        out[label] = {"upload": u["verdict"], "stream": st["verdict"]}
    return out


def compare_parity(old: dict, new: dict) -> int:
    problems = 0
    # Fall back to deriving it, so a baseline captured before this existed
    # still gets checked rather than silently skipped.
    old_p = old.get("path_parity") or path_parity(old)
    new_p = path_parity(new)

    if not new_p:
        print("  no fixture ran through both paths — nothing to compare")
        return 0

    known = {k for k, v in old_p.items() if v["upload"] != v["stream"]}
    now = {k for k, v in new_p.items() if v["upload"] != v["stream"]}

    for label in sorted(now):
        v = new_p[label]
        if label in known and old_p[label] == v:
            print(f"  known    {label}")
            print(f"           upload {v['upload']} vs stream {v['stream']} "
                  f"(accepted in baseline)")
        else:
            problems += 1
            print(f"  NEW DIVERGENCE  {label}")
            print(f"           upload {v['upload']} vs stream {v['stream']}")
            if label in old_p:
                o = old_p[label]
                print(f"           baseline had: upload {o['upload']} vs "
                      f"stream {o['stream']}")

    for label in sorted(known - now):
        print(f"  RESOLVED {label} — paths now agree "
              f"({new_p.get(label, {}).get('upload', '?')})")

    if not problems:
        agree = len(new_p) - len(now)
        print(f"  {agree}/{len(new_p)} fixtures agree across both paths"
              + (f", {len(now)} known difference(s)" if now else ""))
    return problems


# ─── compare ──────────────────────────────────────────────────────

def _close(a, b) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= TOLERANCE
    return a == b


def compare(old: dict, new: dict) -> int:
    problems = 0

    print("── config ──")
    cfg_changed = False
    for k, v in old.get("config", {}).items():
        nv = new.get("config", {}).get(k)
        if v != nv:
            cfg_changed = True
            print(f"  CHANGED  {k}: {v!r} -> {nv!r}")
    if cfg_changed:
        print("  ! Configuration differs. Verdict changes below may be INTENDED —")
        print("    judge them against the config change, not as regressions.")
    else:
        print("  identical")

    print("\n── behaviour ──")
    for label, o in old.get("fixtures", {}).items():
        n = new.get("fixtures", {}).get(label)
        if n is None:
            print(f"  MISSING  {label} (not captured this run)")
            problems += 1
            continue
        for path_name in ("upload", "stream"):
            ob, nb = o.get(path_name), n.get(path_name)
            if ob is None or nb is None:
                continue
            diffs = []
            for key in ("verdict", "call_mean", "max_score", "speech_chunks",
                        "total_chunks"):
                if key in ob and not _close(ob[key], nb.get(key)):
                    diffs.append(f"{key}: {ob[key]} -> {nb.get(key)}")
            os_, ns_ = ob.get("chunk_scores", []), nb.get("chunk_scores", [])
            if len(os_) != len(ns_):
                diffs.append(f"chunk count: {len(os_)} -> {len(ns_)}")
            else:
                moved = [i for i, (a, b) in enumerate(zip(os_, ns_))
                         if not _close(a, b)]
                if moved:
                    worst = max(abs(os_[i] - ns_[i]) for i in moved)
                    diffs.append(
                        f"{len(moved)}/{len(os_)} chunk scores moved "
                        f"(worst {worst:.6f}, first at chunk {moved[0] + 1})"
                    )
            og = [(r["chunk_index"], round(r["score"], 6)) for r in ob.get("gradcam_regions", [])]
            ng = [(r["chunk_index"], round(r["score"], 6)) for r in nb.get("gradcam_regions", [])]
            if og != ng:
                diffs.append(f"gradcam regions: {og} -> {ng}")
            if diffs:
                problems += 1
                print(f"  DRIFT  {label}  [{path_name}]")
                for d in diffs:
                    print(f"           {d}")

    if not problems:
        n_fix = len(old.get("fixtures", {}))
        print(f"  IDENTICAL across {n_fix} fixtures — nothing moved.")

    print("\n── path parity (upload vs stream, same run) ──")
    problems += compare_parity(old, new)
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--capture", action="store_true", help="record the baseline")
    ap.add_argument("--check", action="store_true", help="compare against it")
    ap.add_argument("--no-stream", action="store_true",
                    help="skip the WebSocket path (upload only)")
    ap.add_argument("--file", action="append", default=[],
                    help="extra fixture path (repeatable)")
    args = ap.parse_args()
    if not (args.capture or args.check):
        ap.error("pass --capture or --check")

    if _curl_json(["curl", "-s", f"{API}/health"]) is None:
        print(f"ERROR: no server at {API}. Start it first.")
        return 2

    fixtures = discover_fixtures(args.file)
    if not fixtures:
        print("ERROR: no fixtures found. Pass --file, or restore "
              "demo_recordings/ and backend/presets/.")
        return 2
    print(f"{len(fixtures)} fixture(s)\n")

    fresh = capture(fixtures, with_stream=not args.no_stream)
    for s in fresh["skipped"]:
        print(f"  skipped   {s}")

    if args.capture:
        os.makedirs(os.path.dirname(BASELINE), exist_ok=True)
        with open(BASELINE, "w") as fh:
            json.dump(fresh, fh, indent=2)
        print(f"\nBaseline written to {os.path.relpath(BASELINE, REPO)}")
        print("Re-run with --check after any change.")
        return 0

    if not os.path.exists(BASELINE):
        print(f"\nERROR: no baseline at {BASELINE}. Run --capture first.")
        return 2
    with open(BASELINE) as fh:
        old = json.load(fh)
    print()
    problems = compare(old, fresh)
    if problems:
        print(f"\n{problems} fixture/path pair(s) drifted. If this was "
              f"INTENDED, re-run with --capture to accept the new behaviour.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
