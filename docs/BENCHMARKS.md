# DetectSynth — Measured Performance

> **Version:** 2.0.0 — supersedes 1.0.0 entirely
> **Last updated:** 2026-08-14
>
> **⚠️ Correction notice.** Version 1.0.0 of this document presented a
> stage-by-stage latency budget (≤44 ms clean / ≤59 ms threat) and classification
> figures (EER 4.2%, AUC 0.978, F1 0.945) as if measured. **None of them were.**
> No training run and no benchmark had been executed when they were written, and
> the pipeline they described (EfficientNet-B0 + causal TCN, INT8 quantized) is
> not the pipeline that exists.
>
> This version contains only measurements, each naming its artifact and method.
> Where something has not been measured, it says so rather than estimating.

---

## 1. How these numbers were produced

| | |
|---|---|
| Hardware | Intel x86_64 CPU, 8 cores, 16 GB RAM. **No GPU.** MPS unavailable. |
| Latency method | `benchmark_latency.py` — times the real `process_chunk_sync` path (`fit_length → preprocess_chunk → feature_engine → model`), 1 thread, 500 iterations. Grad-CAM timed separately because it is a threat-conditional post-process; folding it into every-chunk latency would misrepresent the common case. |
| Accuracy method | `evaluate.py` — full-utterance mean over 500 ms windows, using the **same** `score_utterances()` that produces the dev headline, so dev and eval are directly comparable. |
| Model | `weights/detect_synth.d42.pth` — LFCC-LCNN, 242,177 parameters, FP32 |
| Artifacts | `results/latency_results.json`, `results/eval_results_d42.json`, `results/eval_results.json` |

**Percentiles, not means.** Tail latency is what makes a live audio stream
stutter; a mean hides it.

---

## 2. Latency — measured

| Path | Mean | P50 | P90 | **P99** | Max |
|---|---:|---:|---:|---:|---:|
| **Score only** (every chunk) | 9.21 ms | 8.87 ms | 10.48 ms | **14.02 ms** | 53.38 ms |
| **+ Grad-CAM** (threat frames only) | 28.59 ms | 28.24 ms | 30.60 ms | 37.37 ms | 40.42 ms |

Against the 500 ms real-time budget for a 500 ms chunk:

> **Real-time factor at P99: ~19× end-to-end.** A single CPU thread sustains a
> live stream with ~95% headroom, and Grad-CAM still fits inside the budget on
> the frames where it fires.

**⚠️ Correction (2026-08-14).** The score-only row above **excludes the Silero
VAD**, which `process_chunk_sync` runs on *every* chunk. Measured separately:

| VAD stage | mean | P50 | P90 | P99 |
|---|---:|---:|---:|---:|
| Silero VAD (15 × 256-sample windows) | 7.72 ms | 7.56 | 8.63 | **12.11** |

So the honest end-to-end figure is **~26 ms P99 → ~19× real-time**, not 14.0 ms
→ 35.7×. `benchmark_latency.py` timed `fit_length → preprocess_chunk →
feature_engine → model` while its docstring claimed to time "the REAL scored
path". Both the number and the docstring were wrong; the number is corrected
here and the omission is now stated in §7.

**What this means architecturally.** The 242,177-parameter model is what makes
CPU-only deployment viable. This is the reason the project retains an LCNN rather
than adopting a large self-supervised front-end: a ~300M-parameter SSL model
would need a GPU per concurrent call, which does not deploy on telephony
infrastructure.

**Not measured:** network transit and browser capture; throughput under
concurrent load; memory under sustained connections. **The VAD stage was
omitted from the original benchmark** and is reported above from a separate
measurement — `benchmark_latency.py` itself has not yet been changed to include
it inline.
The stage-by-stage breakdown in v1.0.0 was fabricated and has been deleted rather
than replaced with estimates.

---

## 3. Accuracy — measured

### 3.1 Headline

| Split | Attacks | EER | Threshold |
|---|---|---:|---:|
| dev | A01–A06 (**seen in training**) | 16.72% | — |
| **eval** | **A07–A19 (never trained on)** | **24.90%** | 0.3558 |

71,237 eval utterances (7,355 bonafide / 63,882 spoof).

**Only the eval number should be quoted.** Train and dev share attacks A01–A06,
so the dev figure partly measures memorization rather than detection.

### 3.2 Per-attack EER — unseen attacks

| Attack | EER | Attack | EER |
|---|---:|---|---:|
| A09 | 2.11% | A15 | 23.18% |
| A08 | 8.26% | A18 | 23.20% |
| A17 | 13.17% | A16 | 28.24% |
| A19 | 15.69% | A12 | 36.14% |
| A13 | 16.85% | A14 | 39.01% |
| A11 | 19.43% | A10 | 39.21% |
| | | A07 | 43.69% |

Detection spans more than 20× across synthesis methods. A pooled figure alone
would be misleading.

### 3.3 Effect of channel-coloration augmentation

The first honest evaluation exposed **shortcut learning**: A07 and A10 scored
above 50% EER — worse than chance — meaning the model rated those fakes *below*
real speech, having memorized the six training attacks' channel fingerprints.

| | baseline (d41) | + coloration (d42) | Δ |
|---|---:|---:|---:|
| **Pooled eval EER** | **31.36%** | **24.90%** | **−6.46** |
| A07 | 60.15% | 43.69% | −16.46 |
| A10 | 53.66% | 39.21% | −14.45 |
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

Eleven of thirteen improved. The two regressions are on already-easy attacks and
are the in-distribution cost of out-of-distribution robustness.

Note that on the **dev** split (seen attacks) d41 and d42 are effectively tied —
16.75% vs 17.00%, d41 marginally ahead. The gain appears only on unseen attacks.
That divergence *is* the evidence that the augmentation did what it was meant to.

### 3.4 Streaming cost — chunk vs utterance

The evaluator scores whole utterances; the live product scores one 500 ms chunk.
Measured on identical data (800 dev calls, 3,599 chunks, real serving path):

| Scoring unit | EER |
|---|---:|
| Whole utterance (what `evaluate.py` reports) | **17.00%** |
| Single 500 ms chunk (what the live product sees) | **22.73%** |

> **The product operates 5.7 EER points worse than the evaluator**, by
> construction. A rolling 2–4 s context buffer would close most of this without
> any architecture change.

### 3.5 Operating point — not yet calibrated

At the shipped thresholds (0.85 / 0.70 / 0.55), over 800 dev calls:

> **44.5% of genuine callers flagged** (9.2% escalated to `EMERGENCY`).
> **7.0% of spoof calls missed.**

Measured trade-off curve for the shipped aggregator:

| Threshold | Genuine flagged | Spoofs missed |
|---|---:|---:|
| 1.000 | 1% | 69.8% |
| 0.993 | 5% | 30.0% |
| 0.966 | 10% | 20.8% |
| 0.926 | 20% | 12.8% |
| *0.768 (current)* | *44.5%* | *7.0%* |

Two candidate explanations were tested and **rejected**:

- *Non-speech chunks reset the threat counter.* A/B tested: 7.0% → 7.0%, 44.5% → 44.5%. Not a factor.
- *The aggregator is suboptimal.* Five compared; the shipped median-of-3-worst scores 16.50% call EER versus 15.25% for the best alternative — already near-optimal.

The thresholds themselves are the problem, and they were never derived from data.

### 3.6 Degenerate inputs

| Input | VAD | Score | Verdict |
|---|---|---:|---|
| Silence | not speech | 0.0000 | `GENUINE` |
| White noise | not speech | 0.0000 | `GENUINE` |
| DC offset | not speech | 0.0000 | `GENUINE` |
| 1 kHz tone | not speech | 0.0000 | `GENUINE` |

An earlier build scored silence at 1.0 — maximal threat. Fixed and test-covered.

---

## 4. Representation measurements

Diagnostics on the feature front-end, using Fisher discriminant ratio (computed
without fitting, so it cannot overfit) over 800 dev utterances.

| Channel | std (train) | Fisher ratio |
|---|---:|---:|
| Log-Mel | 5.15 | **7.82** |
| LFCC | 72.21 | 2.31 |

Trained first-conv weights measured `‖W_mel‖/‖W_lfcc‖ = 0.954`, where ≈22.5
would be required to offset the input-scale gap. Effective first-layer
contribution was therefore **Log-Mel 4.1% / LFCC 95.9%** — the model was
suppressing the channel carrying 3.4× more class information.

| Representation into a random conv | Fisher | vs shipped |
|---|---:|---:|
| Fused, unnormalized | 3.10 | 1.00× |
| Log-Mel alone | 5.68 | 1.83× |
| **Per-channel normalized fusion** | **6.35** | **2.05×** |
| Global per-row (CMVN-g) | 2.23 | 0.72× |
| Per-utterance CMVN | 1.27 | 0.41× |

The textbook normalization choices measured *worse* than doing nothing.

**Sample-rate ceiling — measured, then falsified as a cause.** At 16 kHz,
**51.2%** of Fisher discriminant energy lies in the 4–8 kHz band that the 8 kHz
telephony premise discards. Naive 16 kHz measured *worse* overall (Fisher 3.59
vs 7.82) because 64 mel bins spread over a doubled range halve low-band
resolution, so the fair test required raising `n_mels` to 128 as well.

**That fair test was run (`d62`) and the hypothesis lost.** 16 kHz + 128 mel
bins + 2.4× parameters produced the best dev EER ever measured here — **1.92%**
— and made unseen-attack EER **worse**, 24.90% → 29.93%. It scored *worse than
chance* on four unseen neural-waveform attacks (A11 68.03%, A10 76.40%,
A12 74.64%), all of which are among the most separable attacks in the eval set.

The Fisher measurement above is therefore **accurate but not causal**: the
discarded band is real information, and recovering it did not help, because the
binding constraint is generalization across attack types rather than available
bandwidth. Retained here rather than deleted so the reasoning chain stays
auditable. See `DECISION.md` D7.1 and D7.3.

---

## 5. Training throughput

| | |
|---|---|
| End-to-end pipeline | ~93 samples/s (8 CPU cores) |
| Full epoch (train 25,380 + dev eval) | ~11 min |
| 20-epoch run | ~4 hours |

Full-scale CPU training is feasible; no subset is required.

---

## 6. Reproducing these numbers

```bash
venv/bin/python benchmark_latency.py                      # → results/latency_results.json
venv/bin/python evaluate.py --weights weights/detect_synth.d42.pth
venv/bin/python scripts/compute_feature_stats.py --data-dir <ASVspoof2019 LA root>
```

---

## 7. Not measured

Stated explicitly so absence is not mistaken for a pass:

- Concurrent-connection throughput and memory under load
- End-to-end latency including network and browser capture
- Cross-dataset generalization (In-the-Wild, ASVspoof 2021 DF)
- Per-demographic accuracy (accent, age, gender)
- Robustness under acoustic coupling (loudspeaker → room → microphone)
- Adversarial robustness
- Performance on synthesis systems released after 2019
