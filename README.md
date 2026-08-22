# Detect-Synth

**Real-time synthetic-voice detection for telephony.** Streams live call audio over WebSocket, scores each 500 ms frame on CPU, and raises a call-level verdict with visual evidence for why.

[![CI](https://github.com/hitanshu04/detect-synth/actions/workflows/deploy.yml/badge.svg)](https://github.com/hitanshu04/detect-synth/actions/workflows/deploy.yml)
![Python](https://img.shields.io/badge/python-3.9%20%7C%203.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2-ee4c2c)
![Tests](https://img.shields.io/badge/tests-156%20across%2017%20suites-brightgreen)

### ▶ [Try it live](https://detect-synth.vercel.app)

**[detect-synth.vercel.app](https://detect-synth.vercel.app)** — upload an audio file, or click *Start monitoring* to stream your microphone.
API: **[detect-synth.onrender.com](https://detect-synth.onrender.com/health)** · Interactive docs: **[/docs](https://detect-synth.onrender.com/docs)**

> The API runs on a free tier that sleeps after 15 minutes idle — **the first request may take ~50 s** while it wakes. Everything after that is fast. Try a clip of at least ~20 seconds: verdicts are held until 30 speech chunks have accumulated, so very short clips return `INSUFFICIENT_EVIDENCE` by design (see [Limitations](#limitations)).

<!-- SCREENSHOT 1 — hero -->
![Detect-Synth console flagging a synthetic caller](docs/media/01-console-flagged.png)
<sub>A Sarvam-generated voice flagged SUSPICIOUS: call mean 0.2543 over 41 speech chunks, three flagged moments marked on the waveform.</sub>

---

## The problem

Voice cloning has made phone fraud cheap. Deepfake detectors, however, are trained and benchmarked on **clean studio audio** — and fraud doesn't happen in a studio. It happens over a phone line: **8 kHz bandwidth, lossy codec compression**. Published work reports up to a **3× increase in Equal Error Rate** under those conditions.

So the detectors that win benchmarks are the ones that degrade where it actually matters.

**Detect-Synth trains on the deployment channel instead of clean audio.** The same 8 kHz + G.711 μ-law preprocessing runs in training, evaluation and live serving through one shared function, so telephony was never a domain shift — it is the native domain.

> This is a recognised problem, not an untouched one: ASVspoof 2021 created an entire evaluation track for transmission effects. This project builds a working real-time system for it and measures the channel cost directly.

---

## Results

All figures are measured and reproducible. Each names the artifact it came from.

### Channel robustness — the core claim

Identical utterances, identical weights, **only the channel varies**.

| condition | EER |
|---|---:|
| clean (16 kHz, no codec) | 18.33% |
| 8 kHz narrowband only | 23.00% |
| G.711 μ-law only | 18.67% |
| **full telephony (8 kHz + G.711)** | **23.00%** |

**1.25× degradation**, against the ~3× reported in the literature.

<sub>`results/telephony_gap_fused.json` · 600 held-out utterances</sub>

### Detection accuracy

| system | EER on unseen attacks |
|---|---:|
| d42 alone | 24.90% |
| d62 alone | 29.93% |
| **fused** | **20.26%** |

**+4.64 points**, 95% paired-bootstrap CI **[4.26, 4.99]**, over **71,237 utterances** and **13 attack algorithms never seen in training**.

The pooled figure hides a wide spread — **8 of 13 attacks are under 11% EER**:

```
A09  0.5%   A08  1.6%   A19  1.9%   A16  4.3%   A17  4.5%
A07  7.4%   A18  9.4%   A13 10.5%
A11 26.1%   A15 30.9%   A14 32.9%   A12 46.4%   A10 51.5%
```

<sub>`results/fusion_equal_weights_eval.json` · ASVspoof 2019 LA eval, A07–A19</sub>

### Real-time performance

| | genuine call | flagged call (Grad-CAM active) |
|---|---:|---:|
| p50 | 56.6 ms | 127.1 ms |
| **p99** | **133.9 ms** | **150.7 ms** |

Against a **500 ms** real-time budget — **3.7× headroom**, on CPU, measured end-to-end through the production WebSocket rather than a synthetic benchmark.

<sub>`results/latency_fused_live.json` · Intel CPU, 4 physical / 8 logical cores</sub>

<!-- SCREENSHOT 2 — genuine call -->
![A genuine caller cleared](docs/media/02-console-genuine.png)
<sub>The same console on a real human voice: GENUINE at 0.1855, no flagged moments, no heatmaps. Specificity matters as much as detection — a firewall that flags everyone is not a firewall.</sub>

---

## Architecture

```mermaid
flowchart LR
    subgraph client["Browser"]
        MIC["Microphone<br/>500 ms frames"]
        UP["File upload"]
    end

    subgraph api["FastAPI"]
        WS["WS /ws/v1/firewall"]
        REST["POST /api/v1/analyze"]
    end

    subgraph engine["Inference engine — shared by both paths"]
        PRE["preprocess_chunk()<br/>8 kHz · G.711 μ-law · pre-emphasis"]
        VAD["Silero VAD gate"]
        FEAT["LFCC features"]
        M1["LCNN d42 @ 8 kHz"]
        M2["LCNN d62 @ 16 kHz"]
        FUSE["Score fusion<br/>z-normalised"]
    end

    subgraph decide["Decision"]
        EV["Call evidence<br/>window_max_mean"]
        VERDICT["Verdict ladder<br/>+ hysteresis"]
        CAM["Grad-CAM<br/>on flagged calls"]
    end

    MIC --> WS --> PRE
    UP --> REST --> PRE
    PRE --> VAD --> FEAT
    FEAT --> M1 & M2 --> FUSE --> EV --> VERDICT
    VERDICT -->|flagged| CAM
    VERDICT --> DB[("SQLite<br/>audit trail")]
```

**Both paths share one engine.** A file and a live call are scored by the same models, aggregated by the same accumulator, and classified by the same function — so they cannot disagree by construction. (They once did, in three independent ways; see `DECISION.md` D7.10.)

### Why these choices

| decision | reasoning |
|---|---|
| **Train on telephony audio** | One `preprocess_chunk()` shared by training, evaluation and serving. Telephony is the native domain, not a domain shift. |
| **Untuned equal fusion weights** | Fitting weights on the dev split selected 0.0/1.0 — discarding a model — and scored **5.03 points worse** on unseen attacks. Dev (A01–A06) ranks these two models backwards relative to eval. |
| **Two models, not one** | They fail on **disjoint attacks**: A07 is 43.7% EER for d42 and 2.5% for d62; A11 is 19.4% and 68.0%. |
| **Call-level verdicts** | Genuine callers average 0.113–0.169 over a call but spike to 0.774. A spike-driven ladder fired EMERGENCY on real humans. |
| **FP32, not INT8** | Grad-CAM needs a backward pass. |
| **SQLite, not Postgres** | One process, a few rows per call. A server database would be complexity for concurrency this workload doesn't have. |

---

## Quickstart

```bash
docker compose up --build
```

Console at **http://localhost:3000**, API at **http://localhost:8000**, interactive API docs at **http://localhost:8000/docs**.

<details>
<summary>Running locally without Docker</summary>

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

FUSION_ENABLED=1 CHANNEL_PROFILE=corpus \
  python -m uvicorn backend.main:app --port 8000

cd frontend && npm install && npm run dev
```

Every setting is environment-overridable — see `.env.example`.
</details>

---

## API

| endpoint | purpose |
|---|---|
| `WS /ws/v1/firewall` | Stream int16 PCM frames, receive a verdict per frame |
| `POST /api/v1/analyze` | Analyse an uploaded file (`.wav .mp3 .flac .ogg .m4a`) |
| `GET /api/v1/calls` | Recent calls, newest first |
| `GET /api/v1/calls/{id}` | One call: scores, evidence regions, verdict |
| `GET /health` | Liveness and model status |
| `GET /config` | The thresholds actually applied (reported == applied) |

<!-- SCREENSHOT 4 — interactive API docs -->
![OpenAPI documentation](docs/media/04-api-docs.png)
<sub>FastAPI generates interactive OpenAPI docs at <code>/docs</code>.</sub>

**Access control is off by default** so local runs need no secret. Set `API_KEY` to require an `X-API-Key` header; `RATE_LIMIT_PER_MINUTE` bounds the expensive endpoint. Uploads are capped by `MAX_UPLOAD_BYTES`.

---

## Deployment

| | | |
|---|---|---|
| **Console** | Vercel | [detect-synth.vercel.app](https://detect-synth.vercel.app) |
| **API** | Render (Docker, free CPU) | [detect-synth.onrender.com](https://detect-synth.onrender.com/health) |

Both deploy from `main` on push. The API image bakes in **the two fusion checkpoints and the Silero VAD cache** — neither is fetched at runtime, because the checkpoints arrive via a bind mount that only exists under local `docker compose`, and the VAD download is a network call at every cold start. On a constrained free tier that download outlived the platform's own port-scan timeout and failed the deploy outright; caching it at build time made cold start sub-second (`DECISION.md` D8.9).

`next.config.ts` emits Next's `standalone` output **only** when `DOCKER_BUILD` is set. Vercel does that packaging itself and needs the ordinary output shape — with `standalone` forced on, its build hook fails on a missing file-trace manifest after everything else has already compiled cleanly.

The API's CORS allowlist is an env var, so the deployed console's origin is configuration and not a code change. It defaults to localhost only.

---

## Explainability

When a call is flagged, Grad-CAM attributes the verdict to its most incriminating speech chunks and returns them **with timestamps**, so the evidence is anchored in the call rather than floating.

<!-- SCREENSHOT 3 — Grad-CAM evidence -->
![Grad-CAM evidence grids](docs/media/03-gradcam-evidence.png)
<sub>The three strongest moments behind one verdict. Each grid is 32×15 cells over frequency (8 kHz at top) × time (500 ms across), with the exact timestamp it came from.</sub>

The map is rendered as the **32×15 grid the model actually produces** — 480 values over frequency × time — not upscaled into a smooth image. An earlier version bilinear-stretched those 480 numbers across ~3.8 million pixels, implying a precision the model does not have, and used a rainbow colormap for a magnitude scale. Both were wrong (`DECISION.md` D7.20).

Grad-CAM is tied to the **call verdict**, not a per-chunk score threshold. Measured across 10 files, the old per-chunk gate fired on both real humans and on three calls ruled GENUINE, and never once on a call the system actually flagged — explanation and decision were perfectly anti-correlated (D7.18).

---

## Testing

```bash
for t in tests/test_*.py; do python "$t"; done
```

**156 tests across 17 suites**, dataset-free by design (synthetic signals, temp files) so CI runs every one without ASVspoof present. CI executes them on **Python 3.9 and 3.10** — the version development runs on and the version the container ships — so local/container skew is proven rather than assumed.

Coverage includes train/serve preprocessing parity, feature-config fingerprinting, checkpoint compatibility, batch-vs-streaming verdict equivalence, concurrency, and the boundary limits.

### Behavioural baseline

Unit tests check structure; they cannot tell you a verdict moved. `scripts/behaviour_baseline.py` pins the actual outputs:

```bash
python scripts/behaviour_baseline.py --capture   # record current behaviour
python scripts/behaviour_baseline.py --check     # verify nothing moved
```

It reports **configuration drift separately from behavioural drift**, because changing the channel profile legitimately moves every verdict — that is an intended change, not a regression.

---

## Limitations

Stated plainly, because a system's failure modes are part of its specification.

- **Absolute EER is not competitive with published SOTA** (~1–2% on this benchmark). Those systems use large self-supervised front-ends fine-tuned on GPUs and are evaluated on clean 16 kHz audio. This is a compact CNN trained from scratch, CPU-only, on telephony-degraded audio.
- **The highest-fidelity neural vocoders remain unsolved.** A10 (51.5%) and A12 (46.4%) are near chance.
- **The acoustic channel is out of scope.** Audio played through a speaker and re-recorded by a microphone is *not separable at any threshold* — measured, with genuine speech falling inside the spoof range. The speaker-and-air path destroys the artifacts the model relies on. This is a telephony system; a microphone in a room is a channel it was never built for.
- **The codec claim rests on G.711**, which is nearly transparent (0.33 EER points, versus 4.67 for the bandwidth reduction). Robustness to genuinely lossy codecs such as GSM or AMR is **not yet measured**.
- **Training attacks are from 2019.** Generalisation to 2026-era TTS is not systematically benchmarked.

---

## Repository

```
backend/      inference engine, training, feature pipeline, API
  main.py     FastAPI app — WebSocket + REST, verdicts, Grad-CAM
  model.py    LCNN with Max-Feature-Map, Grad-CAM
  audio.py    canonical preprocessing (shared by train and serve)
  features.py LFCC front-end
  fusion.py   multi-model score fusion
  storage.py  SQLite audit trail
frontend/     Next.js + TypeScript operator console
tests/        17 suites, dataset-free
scripts/      behavioural baseline
docs/         PRD, architecture, API spec, model card, benchmarks
results/      measured artifacts — every figure above traces here
DECISION.md   architecture decision records with the evidence behind them
```

~12,800 lines of Python, ~2,200 of TypeScript, ~6,900 of documentation.
