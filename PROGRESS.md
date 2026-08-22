# DetectSynth — Project Brief (0 → 100)

> **Purpose.** This file is the single document that takes a reader from knowing
> nothing to understanding this project completely: what it does, how the signal
> actually flows, every number and where it came from, every defect we found and
> how, and what remains broken. It is written to be pasted into a fresh AI
> session as full context, and to be studied before a technical interview.
>
> **Companion files.** `DECISION.md` = *why* each choice was made (ADRs, with
> rejected alternatives). `FLOW.md` = *how execution travels* through the code.
> This file = *where the project stands and how it got here.*
>
> **Rule this project runs on:** no number appears in any document unless a
> measured artifact backs it. Every figure below cites its source.

---

## 0. Status right now (2026-08-15, 01:30)

**Four training runs have converged on a single finding**, and it reframes the
whole project. Read this section before anything else; the rest of the document
assumes it.

```
MODEL LEDGER                          dev (seen A01-A06)   eval (unseen A07-A19)
  d41  baseline aug                          16.72%               31.36%
  d42  + channel coloration                     —                 24.90%   <- SHIPPED
  d51  + feature normalisation                9.30%               26.80%
  d62  + 16 kHz + 2.4x parameters             1.92%               29.93%
  d71  + SpecAugment masking                training              pending
  d72  + one-class objective                  built                pending
```

**Every change that ADDED capability made unseen-attack detection WORSE. The one
change that ever helped REMOVED a shortcut.** That is the thesis the project now
runs on, and it is the answer to "what is the root cause?"

### The root cause, stated precisely

Not a capacity limit. Not missing information. Not resolution. **The model
optimises the wrong thing and therefore selects the wrong features.**

The decisive measurement: `d62` reached the best dev EER ever recorded here
(1.92%) while scoring **worse than chance** on four unseen attacks — meaning it
rated those fakes as *more genuine than real speech*:

```
A11  Tacotron2 + Griffin-Lim   19.43% -> 68.03% EER
A10  Tacotron2 + WaveRNN                 76.40%
A12  WaveNet                             74.64%
A15  neural TTS_VC                       (+39.47 pts)
```

Those same four attacks have **among the highest per-band Fisher separability in
the entire eval set** (A11 scores 4.40 low-band / 5.00 high-band). So the
discriminative information was plainly present and the model **was not using
it**. Extra capacity bought a sharper memorisation of the 6 training attacks,
and precision on 6 attacks is anti-correlated with generalising to 13.

> **Retracted claim.** An earlier version of this document said "51.2% of the
> discriminative energy lives above 4 kHz" and made that Root Cause 1. `d62`
> tested it directly and **falsified it** — recovering that spectrum made eval
> EER worse. A follow-up band hypothesis (that 16 kHz created an easier
> high-band shortcut) is **also not supported**: the supporting gap was
> 1.44 vs 1.18, too small to carry the claim. Both are recorded rather than
> quietly deleted, because the retraction is the finding.

### The two levers, and why only these two

Both attack the confirmed mechanism, and **neither adds capacity**:

1. **D7.1 — SpecAugment masking** (`d71`, training now). Blanks random frequency
   bands and time spans, so "memorise where A01–A06 sit" stops being a reliable
   policy. Same family as D4.2's channel coloration, the only change that ever
   improved eval EER.
2. **D7.3 — one-class objective** (`d72`, built + tested). BCE asks *"which of
   two classes?"*, which assumes the 6 training attacks represent the 13 unseen
   ones. They don't. One-class learning asks *"how far from bonafide?"* — a
   tight cone for genuine speech, a wide exclusion for spoof, and an unclaimed
   gap between the margins so **anything unfamiliar is rejected by default**.
   It removes a parameter (242,176 vs 242,177) rather than adding one.

**Falsifiable prediction, recorded before the results land:** if the thesis
holds, `d71`/`d72` should show **worse dev EER than `d51` (9.30%) and `d62`
(1.92%)** while beating `d42`'s **24.90% eval**. Dev going up while eval goes
down is the signature. If dev collapses toward 2% again, the thesis is wrong.

### The separate, independent problem — the demo channel

Unrelated to accuracy, and measured on ASVspoof PA (real speech through real
speaker+room+mic chains, 27 environments):

| Real humans wrongly flagged | clean studio | through a room |
|---|---:|---:|
| SUSPICIOUS | 1.7% | **21.7%** |
| SYNTHETIC | 0.0% | **10.8%** |

A **13x** rise in false alarms on genuine callers — the system calling the
presenter a deepfake, live on stage. Room-reverb augmentation (D6.4) is built
and tested and gets its own run, kept separate so its effect stays attributable.

| Phase | Attacks | Status |
|---|---|---|
| **1** — SpecAugment masking (`d71`) | root cause | **training**, ~2 h left |
| **2** — one-class objective (`d72`) | root cause | **built, 12 tests green** |
| **2b** — acoustic-coupling run (`d73`) | demo channel | code + 7 tests done |
| **3** — calibrate thresholds, resolve serving contract, re-benchmark latency | both | tooling ready |
| **4** — verify on real phone->laptop recordings | both | needs your recordings |
| **5** — docs to final numbers, then commit | — | last |

### Health

```
tests           85 passing across 12 suites (dataset-free, standalone)
CI              runs the full suite on Python 3.9 + 3.10
committed       NOTHING since e6ee177 - deliberate, per instruction
serving model   weights/detect_synth.pth == d42 (24.90% eval)
```

⚠️ **Two open caveats, both deliberate.**

**Latency.** The published "P99 14.0 ms / ~36x real-time" excluded the Silero
VAD (measured P99 12.11 ms). The honest 8 kHz figure is **~26 ms / ~19x**.
Phase 3 re-benchmarks whichever model ships.

**Serving fingerprint mismatch.** `d42` carries feature fingerprint
`8be693ccab31`; the config default is `f356506c5625` (D5.1 normalization on).
The D5.4 guard therefore fires and `/health` degrades. This is the guard working
as designed — **loudly wrong beats silently wrong** — and `d41` sat in the same
state before. Phase 3 resolves it once the winning model is known, rather than
flipping a global default mid-experiment.

**Realistic target: high-teens eval EER.** Single-digit EER on unseen attacks is
**not achievable** with 6 training attacks and no external data, and should stop
being the goal — see §9 for how to say that in an interview and have it land as
strength rather than excuse.

---

## 1. What DetectSynth is

A **real-time synthetic-voice firewall for telephony**. A live call is streamed
from a browser to a server, which scores every 500 ms of audio and returns a
verdict — is this a real human or a generated voice — plus a visual explanation
of what triggered the decision.

```
browser mic ──► 8 kHz int16 PCM ──► WebSocket ──► FastAPI
                                                    │
                                          VAD gate (is this speech?)
                                                    │
                                    canonical preprocessing (μ-law, RMS, pre-emphasis)
                                                    │
                                    Log-Mel ⊕ LFCC fusion  →  [2, 64, 32]
                                                    │
                                       LFCC-LCNN (242,177 params)
                                                    │
                                     score ∈ [0,1] → median-of-3 → verdict ladder
                                                    │
                                      Grad-CAM (only when score ≥ 0.75)
                                                    │
                                       JSON ──► Next.js dashboard
```

**Why telephony specifically.** Voice-fraud calls arrive through a phone
network, not a studio. Published anti-spoofing research almost always works on
clean 16 kHz audio; this project deliberately targets the degraded 8 kHz μ-law
channel a real attack would traverse. That is the differentiator — and, as
§7 shows, also the source of the hardest remaining limitation.

**Secondary surfaces.** A file-upload analysis endpoint, and a full training
pipeline for ASVspoof 2019 LA.

---

## 2. Running it

```bash
# environment — venv/ is canonical (.venv was deleted; it had a broken numpy 2.x)
venv/bin/python -m backend.main            # start the API on :8000
cd frontend && npm run dev                 # dashboard on :3000

# tests — pytest is NOT installed; every file runs standalone, exit 0 = pass
for t in preprocessing_skew config_ssot model_lcnn train_pipeline evaluate \
         augmentation feature_norm checkpoint_compat client_capture reverb; do
  venv/bin/python tests/test_$t.py       # 4 6 7 10 5 4 6 7 7 7  →  63 total
done

# training — 8 kHz baseline (~8 min/epoch, 20 epochs ≈ 3 h)
venv/bin/python -m backend.train --train \
    --data-dir /Users/apple/Downloads/archive/LA/LA --seed 42

# 16 kHz wideband (D6.2) — ~16 min/epoch, 20 epochs ≈ 5.5 h
venv/bin/python -m backend.train --train --wideband \
    --data-dir /Users/apple/Downloads/archive/LA/LA --seed 42

# acoustic-coupling augmentation (D6.4) — set AUG_REVERB_PROB=0.5 in Config

# held-out evaluation on unseen attacks (~45 min, resumable)
venv/bin/python evaluate.py --weights weights/detect_synth.d42.pth

# latency, and regenerating the feature-normalization constants
venv/bin/python benchmark_latency.py
venv/bin/python scripts/compute_feature_stats.py --data-dir <LA root>
```

**Machine reality.** Intel x86_64 Mac, **4 physical cores** (8 logical —
hyperthreading), 16 GB RAM. torch already uses all 4; training runs at ~85% of
them, so there is no meaningful speed-up available locally. **MPS is physically
unavailable** (`mps.is_built()==True` but `is_available()==False` — it needs
Apple Silicon). All training is CPU. `python3.10` does not exist locally; the
venvs are Python 3.9.6 while `requirements.txt` declares ≥3.10 and the Dockerfile
targets `python:3.10-slim` — an unresolved skew (see §8).

---

## 3. Repository map

| Path | Role |
|---|---|
| `backend/config.py` | Frozen dataclass; **single source of truth** for every hyperparameter and threshold. `from_env()` allows env overrides. |
| `backend/audio.py` | `preprocess_chunk()` (deterministic, shared by all three paths) and `augment_chunk()` (stochastic, train-only). |
| `backend/features.py` | `TelephonyFeatureFusionEngine` — Log-Mel ⊕ LFCC → `[2,64,32]`, then per-channel normalization (D5.1). |
| `backend/model.py` | `DetectSynthNet` — LFCC-LCNN with Max-Feature-Map; `conditional_gradcam()`. |
| `backend/main.py` | FastAPI server, WebSocket handler, `process_chunk_sync()`, verdict ladder, file-upload endpoint. |
| `backend/train.py` | Dataset, augmentation, training loop, `score_utterances()` (the one scorer), EER, checkpointing. |
| `evaluate.py` | **Only** sanctioned reader of the eval split. Pooled + per-attack EER. Never writes weights. |
| `benchmark_latency.py` | P50/P90/P99 on the real serving path. |
| `verify_engine.py` | Drives the **real** `process_chunk_sync()` over dev calls. Reports chunk-level vs utterance-level EER, VAD pass rate, score distributions, degenerate-input guards, and detects checkpoint/feature-config mismatch. |
| `calibrate_thresholds.py` | Freezes a per-chunk score pass, replays it through the **real** `classify_verdict()` under candidate thresholds. Turns the verdict ladder into an output of measurement. |
| `diagnose_eval.py` | Read-only proof of the D3.4 crop bug. |
| `scripts/compute_feature_stats.py` | Regenerates the D5.1 normalization constants from the train split. |
| `frontend/` | Next.js dashboard; WS/API base from `NEXT_PUBLIC_*`. |
| `results/` | Measured artifacts — the evidence behind every number here. |

---

## 4. The signal path, in detail

### 4.1 Capture and framing
The browser captures at hardware rate, resamples to **8 kHz**, and emits
**int16 PCM in 500 ms frames = 4,000 samples**. `process_chunk_sync()` converts
bytes → tensor via `np.frombuffer` (zero-copy view) → `.copy()` → `/32768.0`.

### 4.2 VAD gate — runs on RAW audio, before normalization
Silero VAD scores 256-sample windows and the chunk's **mean** speech probability
is gated at `VAD_THRESHOLD = 0.35`. Order matters: RMS normalization would
amplify an ambient noise floor to target RMS and fool the VAD into calling
silence "speech". Non-speech chunks are **not scored** — `raw_score` stays 0.0,
which is why silence, white noise, DC offset and pure tones all correctly return
`GENUINE` (verified, §6.4).

### 4.3 Canonical preprocessing — one function, three callers
`preprocess_chunk()`: `[bandpass?] → μ-law → RMS → pre-emphasis → fit → clamp`.
Bandpass is **off by default** — 8 kHz already band-limits at 4 kHz Nyquist, and
a 300–3400 Hz telephony bandpass would discard high-frequency vocoder artifacts.
Training adds `augment_chunk()` (packet dropout, noise, channel coloration) as a
**prefix**; the deterministic tail is identical everywhere. This is proven by
`test_preprocessing_skew.py`, not assumed.

### 4.4 Feature fusion
- **Log-Mel**: `n_fft=512` (64 ms), `hop=128` (16 ms), 64 mel bins → `[1,64,32]`, then `log(x + 1e-8)`.
- **LFCC**: 40 coefficients, bilinearly interpolated to 64 rows → `[1,64,32]`.
- Concatenated → **`[2, 64, 32]`**.
- **Per-channel normalization (D5.1)** using fixed train-split constants.

### 4.5 The model — LFCC-LCNN
```
[B,2,64,32] → conv5×5 → MFM → pool → BN   [B,48,32,16]
            → conv1×1 → MFM (NIN) → BN
            → conv3×3 → MFM → pool → BN   [B,64,16, 8]
            → conv1×1 → MFM (NIN) → BN
            → conv3×3 → MFM               [B,32,16, 8]  ← Grad-CAM target
            → pool → BN                   [B,32, 8, 4]
            → flatten → FC → MFM → BN → Dropout(0.3) → FC → Sigmoid  [B,1]
```
**Max-Feature-Map** splits channels in half and takes the element-wise max
(maxout with two pieces): it halves dimensionality and acts as a competitive
feature selector, which suits the sparse, localized artifacts vocoders leave.

### 4.6 Decision layer
`raw ≥ 0.60` increments a consecutive-threat counter; the score window holds the
**median of the last 3** speech chunks. Ladder, top-down:

| Verdict | Condition |
|---|---|
| `EMERGENCY` | smoothed ≥ 0.85 **and** consec ≥ 3 |
| `SYNTHETIC` | smoothed ≥ 0.70 **and** consec ≥ 2 |
| `SUSPICIOUS` | smoothed ≥ 0.55 **and** raw ≥ 0.65 |
| `GENUINE` | otherwise |

Grad-CAM fires only at `score ≥ 0.75`, so the common path pays nothing.

---

## 5. The dataset

**ASVspoof 2019 Logical Access**, at `/Users/apple/Downloads/archive/LA/LA/`
(7.4 GB; 16 kHz mono FLAC, 2–4 s, resampled to 8 kHz on load).

| Split | Utterances | bonafide | spoof | Attacks |
|---|---:|---:|---:|---|
| train | 25,380 | 2,580 (10.2%) | 22,800 | **A01–A06** |
| dev | 24,844 | 2,548 (10.3%) | 22,296 | **A01–A06** |
| eval | 71,237 | 7,355 (10.3%) | 63,882 | **A07–A19 — never trained on** |

Two facts drive everything:
1. **~10% bonafide** → imbalance must be handled (`WeightedRandomSampler`).
2. **eval uses 13 attacks absent from training.** This is the scientific point
   of ASVspoof — generalization to unseen synthesis — and it is why **eval EER
   is the only honest headline number**. `ASVspoofDataset` raises if asked for
   `split="eval"`; only `evaluate.py` may read it.

**Also on disk, unused: ASVspoof 2019 PA — 17 GB of replay data** (audio played
through loudspeakers and re-recorded in real rooms). This is the closest
available match to a demo that plays a call through a phone speaker into a laptop
mic. See §8.

---

## 6. Every measured number

### 6.1 Accuracy
| Model | Dev EER (seen A01–A06) | Eval EER (unseen A07–A19) | Source |
|---|---:|---:|---|
| `d41` (baseline aug) | **16.72%** | **31.36%** | `results/eval_results.json` |
| **`d42` (+ channel coloration)** | not persisted | **24.90%** | `results/eval_results_d42.json` |

**Per-attack, d41 → d42** — 11 of 13 improved:

| Attack | d41 | d42 | Δ |
|---|---:|---:|---:|
| A07 | 60.15% | 43.69% | **−16.46** |
| A10 | 53.66% | 39.21% | **−14.45** |
| A11 | 33.34% | 19.43% | −13.90 |
| A12 | 45.77% | 36.14% | −9.63 |
| A15 | 30.93% | 23.18% | −7.75 |
| A13 | 24.57% | 16.85% | −7.72 |
| A14 | 46.62% | 39.01% | −7.61 |
| A16 | 32.46% | 28.24% | −4.21 |
| A08 | 9.32% | 8.26% | −1.06 |
| A09 | 2.53% | 2.11% | −0.41 |
| A18 | 23.59% | 23.20% | −0.39 |
| A19 | 14.33% | 15.69% | **+1.36** |
| A17 | 11.60% | 13.17% | **+1.57** |

A07 and A10 were **above 50% — worse than chance.** The model was scoring those
fakes *below* real speech. That is the signature of shortcut learning, and the
fix (§7, RC-shortcut) is the strongest single result in the project.

### 6.2 Latency — `results/latency_results.json`, CPU, 1 thread, 500 iterations
| Path | P50 | P90 | **P99** |
|---|---:|---:|---:|
| score only (every chunk) | 8.87 ms | 10.48 ms | **14.02 ms** |
| + Grad-CAM (threat frames only) | 28.24 ms | 30.60 ms | 37.37 ms |

**~36× faster than real-time** against the 500 ms budget. Percentiles, not means,
because tail latency is what makes a live stream stutter.

### 6.3 The serving path, measured directly (800 dev calls / 3,599 chunks)
Driving the real `process_chunk_sync()` with a live `ServerState` and Silero VAD:

| Metric | d42 | d41 |
|---|---:|---:|
| **Chunk-level EER** (what the live product sees) | **22.73%** | 22.84% |
| **Utterance-level EER** (what `evaluate.py` reports) | **17.00%** | 16.75% |
| VAD pass rate | 69.2% | 69.2% |

Two things this establishes:
- **17.00% reproduces the recorded 16.72% dev headline** → the offline evaluator
  and the live product agree; nothing is silently diverging.
- **The product operates 5.7 points worse than the evaluator**, because a single
  500 ms window carries less evidence than a whole utterance. This gap has never
  been reported anywhere and is structural.

**d42 vs d41 is the whole augmentation story in one line:** on *seen* attacks
they are tied (d41 marginally better); on *unseen* attacks d42 wins by 6.5
points. That is exactly what trading in-distribution sharpness for
out-of-distribution robustness looks like.

### 6.4 Product operating point — and it is badly chosen
Replaying those 800 calls through the shipped verdict ladder:

> **44.5% of real human callers get flagged** at some tier (9.2% escalate to
> `EMERGENCY`). Missed spoofs: 7.0%.

Nearly half of genuine callers light up. The measured trade-off curve:

| Threshold | Real callers flagged | Spoofs missed |
|---|---:|---:|
| 0.993 | 5% | 30.0% |
| 0.966 | 10% | 20.8% |
| 0.926 | 20% | 12.8% |
| *0.768 (today)* | *44.5%* | *7.0%* |

Thresholds `0.85/0.70/0.55` were never derived from anything. **Choosing a point
on this curve is an open product decision.**

Two hypotheses were tested and **discarded** — recorded so they are not re-tried:
- *"Pauses reset the threat counter."* A/B tested: 7.0% → 7.0%, 44.5% → 44.5%. Not a real problem.
- *"The aggregator is wrong."* Five tested; shipped `median-of-3-worst` scores 16.50% call EER vs 15.25% for the best alternative. Already near-optimal.

**Degenerate inputs are safe**: silence, white noise, DC offset and a 1 kHz tone
all fail the VAD gate → score 0.0 → `GENUINE`. The historic "silence scores 1.0"
bug is dead.

### 6.5 Feature representation (D5.1)
| | Log-Mel | LFCC |
|---|---:|---:|
| std, train split | 5.15 | 72.21 |
| raw minimum | −18.42 | −1131.37 |
| **Fisher discriminant ratio** | **7.82** | **2.31** |

Trained d42 first-conv weights: `‖W_mel‖/‖W_lfcc‖ = 0.954` (≈22.5 needed to
compensate). Effective layer-1 contribution **before**: Log-Mel 4.1% / LFCC
95.9%. **After D5.1**: Log-Mel 37.6%, channel ratio 22.2× → 1.6×, Fisher at
layer 1 **3.10 → 6.35 (2.05×)**.

### 6.6 Throughput
~93 samples/s end-to-end on 8 CPU cores → **~11 min/epoch** over the full
train + dev splits. Full-scale CPU training is feasible; no toy subset needed.

---

## 7. How it got here — the history that matters

The project began as a **well-engineered shell with no working ML**: the model
was untrained, and every headline metric (4.2% EER, 0.978 AUC, ~1.8M params, 75%
INT8 reduction, ≤44 ms) was fabricated — no training run had ever happened.
Silence scored 1.0. What follows is how that became real.

**Phase 0 — environment.** `.venv` had numpy 2.0.2, ABI-incompatible with torch
2.2.2. Pinned `numpy==1.26.4`, pinned the whole stack exactly, and found a
missing runtime dep (`python-multipart`) that would have crashed the upload
endpoint on first use in a clean build.

**Phase 1A — train/serve skew.** Three different preprocessing chains existed
(live, file, training). Collapsed into one shared `preprocess_chunk()`; proven
byte-identical by test, not by inspection.

**Phase 1B — config SSOT.** The server *reported* thresholds 0.98/0.92/0.75 while
*applying* 0.85/0.70. Verdict logic and VAD now read Config; reported == applied.

**Phase 2 — the architecture was incoherent.** The original model ran
EfficientNet-B0, reshaped the `[256,8,4]` freq×time map into a `[256,32]`
"temporal" sequence, and ran a *causal* TCN over it — but the flatten is
frequency-major, so "causality" was protecting an ordering that did not exist,
and only 4 real time steps survived. Replaced with an **LFCC-LCNN** (242,177
params): 2D stays 2D, plain convs vectorize on CPU, and it is the recognized
ASVspoof baseline.

**Phase 3 — training, and a costly wrong diagnosis.** Dev EER plateaued near 27%.
The diagnosis was "the cosine LR horizon is 100 epochs so the LR never anneals."
The schedule was fixed, the model retrained — and **EER did not move while LR
dropped 100×**. That falsified the hypothesis cleanly: if two orders of magnitude
of LR change nothing, the bottleneck is not optimization.

**D3.4 — the ~10-point measurement bug.** Dev EER was being scored on **one
random 500 ms crop per file**. Re-scoring whole utterances moved 26.7% → 17.0%
**with no retraining**. The model had always been better than the metric said —
and worse, model selection had been optimizing against that noisy ruler.

**D3.5 — stop guessing, audit once.** After the reactive train-diagnose-retrain
loop, the whole pipeline was audited in one pass while a run was still on epoch 1
(so killing it would cost minutes). Verdict: no correctness bug in the running
configuration. Regression tests were added for the untested eval glue — the exact
gap that let the crop bug survive.

**Phase 4 — the honest number.** `score_utterances()` became the single scorer
for both dev and eval, so the two are byte-identical and comparable. First honest
eval: **31.36%** on unseen attacks, with A07 at 60% and A10 at 54% — *worse than
chance*.

**D4.2 — shortcut learning, diagnosed and fixed.** Scoring unseen fakes *below*
real speech means the model had memorized the six training attacks' channel
fingerprints rather than learning synthesis artifacts. Adding randomized
convolutive channel coloration and a louder noise floor (train-only) broke the
shortcut: **31.36% → 24.90%**, with A07 −16.5 and A10 −14.5.

**D5.1 — the feature fusion was suppressing its best channel.** See §6.5. This is
the most recent change and the largest measured information loss found so far.

---

## 8. Known defects — honest, ranked, open

| # | Defect | Evidence | Status |
|---|---|---|---|
| 1 | **`d42` is stale after D5.1 — and it fails SILENTLY.** Fed normalized features it was not trained on, it returns ~0.99 for *every* input: chunk EER **54.55%**, class medians 0.9930 vs 0.9920. With `--legacy-features` the same checkpoint gives 17.46%. A checkpoint and a feature config are a matched pair. | D5.3/D5.4, measured | **Guarded.** `train.py` writes a fingerprint sidecar; `load_model()` compares it and logs a loud ERROR; `/health` degrades to `"degraded"`. Existing checkpoints backfilled with the legacy fingerprint `8be693ccab31`. Retrain (`d51`) running — it predates the guard, so it needs a sidecar written after it finishes. |
| 2 | **The product ships at 44.5% false-alarm.** Thresholds were never derived from data. | §6.4 | Open product decision |
| 3 | **LFCC axis semantics are incoherent.** Log-Mel row *i* is a frequency; LFCC row *i* is a cepstral coefficient. Stacking them asserts a spatial correspondence that does not exist — the same class of error D2.1 removed from the model. The 40→64 bilinear interpolation also cannot add information. | §6.5 | Open; needs a model-shape change |
| 4 | **500 ms context starves the decision.** Chunk EER 22.73% vs utterance 17.00%. A rolling 2–4 s buffer would close it with no architecture change. | §6.3 | Open (flagged since Phase 2, never implemented) |
| 5 | ~~**Half the discriminative signal is above the 4 kHz ceiling.**~~ At 16 kHz, 51.2% of Fisher energy lies in 4–8 kHz — *accurate, but not the cause*. `d62` ran the fair test (16 kHz **+ 128 mel bins + 2.4× params**) and **falsified it**: dev 1.92% (best ever), eval 24.90% → **29.93%**. Bandwidth is not the binding constraint; generalization across attack types is. | D7.1 | **Closed as a defect, retained as a lesson** |
| 5b | **Only 6 training attacks vs 13 unseen eval attacks.** This is the real ceiling, and no lever in this repo removes it — augmentation and objective changes reduce *reliance* on the 6, but cannot show the model an unseen artifact. | D7.1, D7.3 | Open; fixable only with more data or a self-supervised frontend |
| 6 | **Demo domain shift.** A demo played through a phone speaker into a laptop mic passes through room reverb and device responses the model has never seen. The 17 GB PA replay set on disk is the closest available match. | — | Open, highest demo risk |
| 7 | ~~**Nothing since `e6ee177` is committed.**~~ | `git log` | **Closed 2026-08-23.** Public at `github.com/hitanshu04/detect-synth`, CI green on a 3.9/3.10 matrix. Deployed: console on Vercel, API on Render. Verified from outside the machine — `de374af350df`, `EMERGENCY 0.780473` vs local `0.780472` (CPU float rounding). `demo_recordings/`, `backend/presets/` and `results/*.npz` are deliberately excluded (privacy / corpus licence / size); the two production checkpoints are **included**, because a clone cannot start without them. |
| 8 | ~~`conditional_gradcam` swallows exceptions silently~~ | D5.5 | **Fixed.** Still returns `None` (inference must never crash over a heatmap) but logs with `exc_info=True`. `model.py` gained a logger. |
| 9 | ~~Docs claim ~1.8M params, INT8, EfficientNet~~ | D5.2 | **Fixed.** README / MODEL_CARD / BENCHMARKS rewritten around measured numbers; deployment guide's deleted-checkpoint path corrected; remaining docs bannered. `ARCHITECTURE.md` still details the removed design (bannered, not rewritten). |
| 10 | ~~Frontend Dockerfile copies a non-existent `public/`~~; ~~presets are synthetic tones~~ | D5.5, D5.6 | **Both fixed.** `frontend/public/` created. Presets regenerated from real ASVspoof speech: bonafide + three spoof clips spanning measured difficulty (A09 2.11% / A13 16.85% / A10 39.21%) so the demo shows the honest failure mode. Scores still to be measured against `d51`. |
| 11 | ~~Python version skew unverified: local 3.9.6, Docker `python:3.10-slim`~~ | D5.10 | **Closed.** CI now runs the full suite on a **3.9 + 3.10 matrix**, proving both. Local can't (`python3.10` doesn't exist here) — which is precisely why it belongs in CI. |
| 12 | **The Phase-1A skew proof stops at the WebSocket boundary.** Browser capture, resampling, framing and the client silence gate are upstream of it. | D5.7, D5.8 | **Audited, partly closed.** int16 round-trip error 4.5e-05 (negligible); frame size 8000 B matches `EXPECTED_FRAME_BYTES`; silence gate drops only **0.2%** of chunks the server would have scored; gate moved to Config + `/config`. **Still open:** no automated parity test covers the client transform — all of the above was measured by hand. |
| 13 | ~~Frontend decimates to 8 kHz with no anti-aliasing filter~~ | D5.7 | **Guarded.** Aliasing is real and proven (6 kHz tone → RMS 0.707 folded to 2 kHz vs 0.004 properly resampled). Measured EER impact on ASVspoof-derived audio was **zero** — but that audio is 16 kHz-sourced, so the test could not exercise the failure mode; real broadband mic input is unmeasured. Conditional low-pass added (only when the AudioContext isn't already 8 kHz, cutoff 3800 Hz to preserve the discriminative 3.5–4 kHz band). |

---

## 9. Interview preparation

The questions below are the ones this project actually invites. Answers are
grounded in measurements above — every one is defensible under follow-up.

### "What's your EER?"
> **24.90% on the ASVspoof 2019 eval set — 13 synthesis methods never seen in
> training — under 8 kHz μ-law telephony degradation. On the dev split, which
> shares attacks with training, it's 16.72%.** I report the eval number because
> the dev number partly measures memorization.

Never quote a single number without the seen/unseen distinction. That distinction
*is* the signal that you understand the field.

### "That's high. State of the art is ~1%."
> Two separate reasons, and I can defend both.
>
> **The first is my problem definition.** Published systems work on clean 16 kHz
> audio. I resample to 8 kHz μ-law to match a real phone channel, which discards
> everything above 4 kHz. That's a deliberate trade for the deployment target,
> and it costs real accuracy.
>
> **The second is more interesting, and it's what I actually spent my time on.**
> I originally believed the 8 kHz ceiling was the dominant cause — I'd measured
> that 51% of Fisher discriminant energy sits above 4 kHz. So I retrained at
> 16 kHz with double the mel resolution and 2.4× the parameters. **Dev EER went
> from 16.72% to 1.92% — the best I'd ever seen — and unseen-attack EER got
> *worse*, 24.90% to 29.93%.** My hypothesis was wrong, and the experiment is
> what told me.
>
> What it exposed is that my bottleneck was never bandwidth. It was that
> ASVspoof 2019 LA trains on 6 attacks and evaluates on 13 different ones, and
> **every bit of capacity I added went into modelling those 6 more precisely.**
> The proof is that the 16 kHz model scored *worse than chance* on four unseen
> attacks — it rated those fakes as more genuine than real speech — even though
> those attacks are among the most linearly separable in the eval set. The
> information was there. The model wasn't using it.

**Why this answer is strong:** it contains a falsified hypothesis, a measurement
that falsified it, and a correct diagnosis derived from the failure. Interviewers
at this level are testing whether you update on evidence. A candidate who says
"half the signal is above 4 kHz" and stops has one fact; a candidate who says "I
believed that, tested it, and it was wrong — here's what was actually happening"
has demonstrated the skill they're hiring for.

### "So what did you do about it?" *(the natural follow-up — have this ready)*
> I stopped adding capability and started removing shortcuts, because that's what
> the evidence supported: across four runs, **every change that added capability
> hurt unseen-attack EER, and the only change that ever helped removed a
> shortcut** — channel-coloration augmentation, 31.36% → 24.90%.
>
> Two levers, neither of which adds a parameter. **SpecAugment masking**, so no
> fixed frequency band or time span can be relied on. And more fundamentally,
> **I changed the loss.**

### "Why change the loss?" *(the strongest technical answer in the project)*
> Because binary cross-entropy is asking the wrong question. It asks *"which of
> these two classes?"*, and that quietly assumes the spoof examples in training
> represent the spoof examples at test time. In anti-spoofing that assumption is
> **false by construction** — you will never have tomorrow's attacks in today's
> training set. A BCE head learns a boundary between "the bonafide I saw" and
> "the 6 attacks I saw", and **nothing constrains where a 7th attack lands.** It
> can fall on the bonafide side with total confidence. That's exactly what my
> 16 kHz model did.
>
> So I reframed it as **one-class learning**: model bonafide compactly and treat
> everything else as outlier. A single learnable centre, cosine similarity as the
> score, and asymmetric margins — genuine speech pulled inside cos ≥ 0.9, spoof
> pushed outside cos ≤ 0.2. **The gap between those margins is the whole point:**
> it's a region training never asks anything to occupy, so anything unfamiliar
> lands there and is rejected by default. An unseen attack doesn't have to
> resemble a known attack to be caught — it only has to fail to resemble genuine
> speech.
>
> And it *removes* a parameter rather than adding one — 242,176 vs 242,177,
> because a bias term is meaningless once both vectors are L2-normalized.

If pushed on novelty: this is Zhang et al. 2021 (IEEE SPL), and say so. The
credit-worthy part isn't inventing it, it's **diagnosing that the objective was
the problem** from your own failed experiment before reaching for it.

### "Why is this hard? Why can't you just get to 1%?"
> Because the honest ceiling here is set by **attack diversity, not by my
> model.** Train has 6 attacks; eval has 13 unseen ones. Every lever I have left
> — augmentation, objective, architecture — makes the model *less* reliant on
> those 6, but none of them can show it a synthesis artifact it has never seen.
> The genuine fix is more diverse training attacks, or a self-supervised frontend
> like wav2vec2/XLS-R pretrained on far more speech than I have.
>
> I didn't use XLS-R deliberately: it's ~300M parameters, and this system has a
> real-time telephony latency budget on CPU — currently ~26 ms per 500 ms chunk,
> about 19× real-time. That's the trade I chose, and I'd revisit it if the
> deployment target allowed a GPU.

**Do not apologise for the number.** Being able to say precisely *why* 1% is out
of reach, and what you'd need to get there, reads as senior. Claiming you'd hit
1% with more time reads as junior.

### "Walk me through a bug you found."
The strongest one, and it needs no apology:
> Dev EER plateaued at ~27%. I hypothesized the learning-rate schedule and fixed
> it — **and EER didn't move while LR dropped 100×**. That falsified my own
> diagnosis: if two orders of magnitude of LR change nothing, it isn't
> optimization. So instead of retraining again I re-scored the existing model
> three ways and found the evaluation was using **one random 500 ms crop per
> file**. Scoring whole utterances moved it 26.7% → 17.0% **with zero retraining**.
> The model had always been better than the metric; worse, model selection had
> been optimizing against a noisy ruler.

This lands because it shows a wrong hypothesis, a falsifying test, and a fix
found by measuring rather than guessing.

### "How do you know your model generalizes?"
> I don't assert it — I measured per attack. Nine of thirteen unseen attacks
> generalized well, but **A07 and A10 scored above 50% EER — worse than chance**,
> meaning the model rated those fakes *below* real speech. That's the signature
> of shortcut learning: trained on only six attacks, it had memorized their
> channel fingerprints instead of synthesis artifacts. I added randomized
> convolutive channel coloration so that shortcut stopped working, retrained
> once, and **A07 fell 16.5 points, A10 fell 14.5, pooled went 31.4% → 24.9%**.
> Two easy attacks regressed about 1.5 points — that's the in-distribution cost
> of out-of-distribution robustness, and I chose it knowingly.

### "Why LCNN and not a transformer / wav2vec2?"
> Accuracy isn't the only axis. My measured serving latency is **P99 14 ms per
> 500 ms chunk on one CPU thread — about 36× real-time**. An SSL front-end is
> ~300M parameters and needs a GPU per call, which cannot deploy on telephony
> infrastructure. LCNN over LFCC is the recognized ASVspoof baseline, it's 242K
> parameters, and it keeps the product deployable. If I had GPU serving I'd
> revisit it — and I'd report both numbers.

### "Why do Log-Mel and LFCC both exist?"
Answer with the defect you found — it's far stronger than the design rationale:
> They're complementary in principle, but I measured that they came out of
> torchaudio on incomparable scales — **std 5.15 versus 72.21**. They enter the
> same first conv through shared weights, and the trained model never
> compensated: `‖W_mel‖/‖W_lfcc‖` was 0.954 where ~22.5 was needed. So Log-Mel
> contributed **4% of layer-1 signal — despite carrying 3.4× more class
> information by Fisher ratio**. My fusion was performing *worse than dropping
> LFCC entirely*. I standardized each channel with fixed train-split constants
> and recovered **2.05×** more information at layer 1.

### "Why not just use CMVN?"
> Because I tested it and it's worse. Per-row CMVN measured **0.72×** and
> per-utterance CMVN **0.41×** versus the raw baseline, while per-channel
> normalization measured **2.05×**. Per-row and per-utterance schemes flatten the
> relative variance across frequency bins, and that relative structure is itself
> discriminative. The textbook answer would have cost me a four-hour retrain to
> discover.

### "How do you handle class imbalance?"
> ASVspoof LA is about 90% spoof. I use a `WeightedRandomSampler` so gradients
> are balanced, but I deliberately left the **metric** alone: EER is
> threshold-sweeping and prior-independent, so re-weighting it would misrepresent
> performance. Balance the training signal, not the yardstick.

### "How do you know your training and serving agree?"
> By construction and by test. There's one `preprocess_chunk()` shared by
> training, the live WebSocket path and file upload, and a test feeds one
> waveform through all three and asserts **byte-identical** tensors. Before that
> there were three divergent chains. Same principle in evaluation: dev and eval
> EER come from one `score_utterances()`, so the comparison can't silently drift.

### "What's still broken?"
Have this ready — volunteering it reads as confidence, not weakness:
> Four things. My verdict thresholds were never calibrated, so the product
> currently flags **44.5% of genuine callers** — I have the measured trade-off
> curve and picking an operating point is a product decision. The LFCC channel is
> stacked on a cepstral axis against Log-Mel's frequency axis, which asserts a
> spatial correspondence that doesn't exist. Each decision uses only 500 ms, and
> I measured that costs 5.7 EER points versus whole-utterance scoring. And my
> current checkpoint predates the normalization fix, so it needs one retrain
> before I quote a new number.

### "Tell me about a failure that didn't announce itself."
Silent failures are the ones senior engineers get asked about, and this one is
recent and concrete:
> I changed my feature normalization, which changed the input distribution. My
> existing checkpoint had been trained on the old one. It didn't crash — it
> returned scores around 0.99 for **every** input, real or fake. Class medians
> collapsed to 0.9930 versus 0.9920, and EER went to 54% — worse than chance,
> delivered with high confidence. The API looked healthy the whole time.
>
> The lesson is that a checkpoint and its feature configuration are a matched
> pair, not independent settings. I added a detector: if the two class medians
> land within 0.02 of each other, the verifier prints the likely cause and the
> flag to fix it, because collapsed separation is the signature of a distribution
> mismatch. I also added a `--legacy-features` switch so old checkpoints stay
> evaluable on the distribution they were trained for. The stronger fix — stamp
> the feature config into the checkpoint and refuse to load on mismatch — is the
> next step; I deferred it only because a training run was in flight and changing
> the save format mid-run would have produced an unreadable checkpoint.

The follow-through matters more than the bug. The fix that shipped:
`Config.feature_fingerprint()` hashes only the fields that change what the
network sees; `train.py` writes it beside every checkpoint; `load_model()`
compares it and logs an actionable error; and **`/health` degrades to
`"degraded"`** so monitoring catches it when nobody is reading logs.

Two design details are worth volunteering, because they're what an interviewer
probes next:
> **Thresholds and connection limits are deliberately excluded from the hash.**
> They don't change the feature distribution. If they invalidated a checkpoint,
> every ops tweak would raise a false alarm and people would learn to ignore the
> warning — destroying it at exactly the moment it matters. A guard that cries
> wolf is worse than no guard.
>
> **I used a sidecar file rather than embedding the hash in the `.pth`.**
> Embedding is stronger, but it changes the checkpoint format, and a missing
> field must read as *unknown*, never as a false *mismatch* — otherwise every
> historical checkpoint fails on upgrade. I also backfilled sidecars for the old
> checkpoints so they report a precise mismatch instead of a vague warning.

### "How do you make long-running jobs survivable?"
A real incident, not a hypothetical:
> My 4-hour CPU training run died at epoch 3 overnight. No traceback, no OOM
> message — the process just wasn't there. The absence of a stack trace was
> itself the clue: a Python error leaves a stack, an OOM kill leaves a jetsam
> entry, an external termination leaves nothing. `uptime` said **"up 9 mins"** —
> the machine had slept and rebooted. Environmental, not a code defect. Checking
> *how* it died before guessing *why* saved me hunting through the training loop.
>
> It cost me nothing, because I write a per-epoch resume checkpoint carrying
> model, optimizer, scheduler and epoch. I restarted at epoch 4 with the LR
> schedule intact. The subtle part is the scheduler: if you only checkpoint
> weights, a restart resets the cosine schedule and you silently get a *different
> run* than the one you designed — which is exactly the class of bug that makes
> results irreproducible. Then I relaunched under `caffeinate -is`, because sleep
> was the root cause and a restart-watchdog would only treat the symptom.

### "How do I know any of these numbers are real?"
This question decides whether the rest of the interview is a conversation or a
cross-examination. The answer is a command, not a claim:
> Every number traces to a committed artifact and a named script. Eval EER comes
> from `results/eval_results_d42.json`, produced by `evaluate.py`; latency from
> `results/latency_results.json`, produced by `benchmark_latency.py`. You can
> re-run either. The docs also carry correction notices — the original model card
> published a per-system detection table for VALL-E, XTTS and Bark that was
> **fabricated**; none of those systems are even in ASVspoof 2019. I found it,
> deleted it, and left a notice saying so rather than quietly removing it.

Volunteering a *corrected* fabrication is far stronger than hoping nobody checks.
It demonstrates the audit happened and that you'd rather be right than look good.

### Rapid fire
| Q | A |
|---|---|
| What is EER? | The threshold where false-accept equals false-reject. Prior-independent, so it doesn't flatter an imbalanced set. |
| What does MFM do? | Splits channels in half, takes element-wise max. Maxout with two pieces — halves dimensionality and acts as a competitive feature selector. |
| Why is VAD before normalization? | RMS normalization would amplify an ambient floor to target RMS and fool the VAD into calling silence speech. |
| Why is Grad-CAM conditional? | It needs a backward pass — ~28 ms vs ~9 ms. Gating it at 0.75 keeps the common path cheap. |
| Why FP32, not INT8? | Only Linear/Conv1d quantize, so the measured saving was ~1%, and Grad-CAM needs autograd. The old "75% reduction" claim was deleted. |
| Why 500 ms? | Product latency target. I measured its cost: 5.7 EER points versus utterance-level. A rolling buffer would recover it. |
| Biggest lesson? | Measure before retraining. Two of my three largest gains came from re-scoring an existing model, not from training a new one. |

---

## 10. What happens next

**Done since this section was last written** (2026-08-23):

- ~~Retrain with D5.1 active~~ — `d51` finished; superseded by the **d42+d62
  equal-weight fusion** that now serves (20.26% eval EER vs 24.90% for d42
  alone, +4.64 points, 95% paired-bootstrap CI [4.26, 4.99]).
- ~~Calibrate the verdict thresholds~~ — done, and the ladder is now swapped to
  the **fused scale** at the point fusion is switched on, so a threshold can
  never be paired with the wrong score distribution (D7.8).
- ~~Commit; deployment~~ — public, deployed, CI green (defect 7 above).
- **Not** an EER regression gate in CI: it needs the 7.4 GB licensed corpus,
  which CI cannot have. Stated in the workflow file so a green run is not
  over-read.

**Open, in the order they are worth doing** — the four measurement items are
specified in full in `docs/ROADMAP.md` (evidence, exact files, expected result,
what failure looks like, rollback):

1. **Reverb augmentation** — `AUG_REVERB_PROB` is implemented, has 7 passing
   tests, and has never been switched on. Real humans recorded in a room read
   0.3651 and 0.5412 (SYNTHETIC / EMERGENCY) — the model has never seen
   reverberant *bonafide* speech. Costs sleep, not working time. Only item that
   changes the weights.
2. **Measure a genuinely lossy codec (GSM 06.10)** — the headline claim says
   *"and lossy codec compression"*, but G.711 costs only 0.33 EER points versus
   4.67 for the bandwidth cut. What is currently proven is **narrowband**
   robustness; the compression half is untested because it was tested with
   something that barely compresses.
3. **Bootstrap CI on the telephony measurement** — the *secondary* fusion claim
   carries an interval and the **headline** telephony claim does not. One hour.
4. **Aggregate Grad-CAM across many clips** — the brief says the system works by
   *"identifying neural vocoder artifacts"*. What exists is a discriminator plus
   per-clip attribution; nothing yet shows the model attends to vocoder
   artifacts specifically. The project's headline mechanism is currently a
   framing, not a finding.
5. **Rolling 2–4 s context buffer** — closes the 5.7-point chunk-vs-utterance gap, no architecture change.
6. **Fix the LFCC axis incoherence** (defect 3) — needs a model-shape change.
7. **Client-transform parity test** (defect 12) — the only part of the
   train/serve chain still verified by hand rather than by a test.
