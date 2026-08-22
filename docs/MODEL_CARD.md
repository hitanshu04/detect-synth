# DetectSynth — Model Card

> **Version:** 2.0.0 — supersedes 1.0.0 entirely
> **Last updated:** 2026-08-14
> **Reference:** [Model Cards for Model Reporting (Mitchell et al., 2019)](https://arxiv.org/abs/1810.03993)
>
> **⚠️ Correction notice.** Version 1.0.0 of this card described a different
> architecture (EfficientNet-B0 + causal TCN, ~1.8M parameters) and reported
> evaluation results — including a per-system detection table for VALL-E, XTTS,
> Bark, RVC, So-VITS-SVC, OpenVoice and Fish Audio — that were **never
> measured**. No training run had occurred when those numbers were written, and
> none of those systems appear in the training or evaluation data. Every figure
> in this version cites the artifact it came from.

---

## 1. Model overview

| Property | Value |
|---|---|
| Name | `DetectSynthNet` |
| Architecture | **LFCC-LCNN** — Light CNN with Max-Feature-Map activation |
| Task | Binary classification — genuine vs. synthetic speech |
| Input | Fused `[2, 64, 32]` tensor (Log-Mel ⊕ LFCC, per-channel normalized) |
| Output | Scalar in `[0, 1]` (0 = genuine, 1 = synthetic), Sigmoid |
| **Parameters** | **242,177** (110,784 trunk + 131,393 head) |
| **Model size** | **985 KB, FP32** |
| Precision | FP32 only. INT8 was evaluated and **removed** — see §4.4 |
| Device | Resolves CUDA → MPS → CPU. Developed and trained on CPU. |

Reference architecture: Lavrentyeva et al., *STC Antispoofing Systems for the ASVspoof2019 Challenge* (LCNN + MFM baseline).

### 1.1 Architecture

```
input [B, 2, 64, 32]
  → conv 5×5 → MFM → maxpool → BN        [B, 48, 32, 16]
  → conv 1×1 → MFM (network-in-network) → BN
  → conv 3×3 → MFM → maxpool → BN        [B, 64, 16,  8]
  → conv 1×1 → MFM (network-in-network) → BN
  → conv 3×3 → MFM                       [B, 32, 16,  8]  ← Grad-CAM target
  → maxpool → BN                         [B, 32,  8,  4]
  → flatten → FC → MFM → BN → Dropout(0.3) → FC → Sigmoid   [B, 1]
```

**Max-Feature-Map** splits the channel axis in half and takes the element-wise
maximum (maxout with two pieces). It halves dimensionality and acts as a
competitive feature selector, which suits the sparse, spatially localized
artifacts vocoders leave in a spectrogram.

**Why LCNN and not the previous EfficientNet+TCN.** The prior design flattened
an `[8, 4]` frequency×time grid into a 32-step "temporal" sequence and ran a
*causal* TCN over it. The flatten is frequency-major, so the causality constraint
was protecting an ordering that did not exist, and only 4 genuine time steps
survived. LCNN keeps the representation 2D throughout. It is also faster on CPU:
EfficientNet's depthwise-separable convolutions are memory-bandwidth-bound.

---

## 2. Intended use

**Primary.** Real-time detection of synthetic speech in telephony-grade audio, as
a supplementary security layer in front of voice-biometric authentication.

**Intended users.** Security operations teams, IVR platform integrators, and
compliance reviewers auditing voice authentication decisions.

**Out of scope.** Speaker identification or verification; speech recognition;
non-speech audio classification; forensic analysis of pre-recorded audio; and —
emphatically — **use as a sole authentication gatekeeper.** At its current
operating point this model flags a large fraction of genuine callers (§5.4).

---

## 3. Training data

**ASVspoof 2019 Logical Access.** 16 kHz mono FLAC, resampled to 8 kHz on load.

| Split | Utterances | bonafide | spoof | Attacks |
|---|---:|---:|---:|---|
| train | 25,380 | 2,580 (10.2%) | 22,800 | **A01–A06** |
| dev | 24,844 | 2,548 (10.3%) | 22,296 | **A01–A06** |
| eval | 71,237 | 7,355 (10.3%) | 63,882 | **A07–A19 — never trained on** |

Two properties determine everything downstream:

1. **~10% bonafide.** Handled with a `WeightedRandomSampler` so gradients are
   class-balanced. The *metric* is deliberately left alone — EER sweeps a
   threshold and is prior-independent, so re-weighting it would misrepresent
   performance.
2. **The eval split uses 13 synthesis methods absent from training.** This is the
   scientific point of ASVspoof, and it is why **eval EER is the only headline
   number quoted.** `ASVspoofDataset` raises if asked for `split="eval"`; only
   `evaluate.py` may read it, and it can only score.

**Not represented in training:** any synthesis method released after 2019, any
non-English speech beyond what ASVspoof contains, and any acoustic-coupling
channel (a call replayed through a loudspeaker into a microphone).

---

## 4. Training procedure

### 4.1 Augmentation — train-only, applied *before* the shared deterministic chain

| Stage | Detail |
|---|---|
| Random convolutive channel coloration | up to 3 random peaking-EQ biquads per utterance |
| Stochastic packet dropout | zeroes 10–50 ms slices |
| Additive noise | 10–40 dB SNR |

μ-law companding, RMS normalization and pre-emphasis are **not** augmentation —
they live in `preprocess_chunk()`, which training and both serving paths share
byte-identically. Gain jitter was removed because RMS normalization nullifies it.

### 4.2 Hyperparameters

| Parameter | Value |
|---|---|
| Optimizer | AdamW, weight decay 1e-4 |
| Learning rate | 1e-3 peak |
| Schedule | 5-epoch linear warmup → cosine anneal to ~1e-5 |
| **Epochs** | **20** (see note) |
| Batch size | 64 |
| Loss | `BCELoss` (model emits Sigmoid probabilities) |
| Gradient clipping | max_norm 1.0 |
| Early stopping | patience 10 |
| Seed | 42 |

**Note on epochs.** This was 100 and it was a trap: the cosine horizon is tied to
the epoch count, so at 100 the learning rate barely moved for dozens of epochs.
Setting it to 20 makes the annealing real and fits ~4 h of CPU training.

### 4.3 Feature normalization

Log-Mel and LFCC leave torchaudio at incomparable scales (train-split std **5.15**
vs **72.21**). Both enter the same first convolution, and a trained model was
measured *not* to compensate — Log-Mel contributed only **4.1%** of first-layer
signal despite carrying **3.4× more class information** (Fisher ratio 7.82 vs
2.31). Each channel is therefore standardized using **fixed constants computed
over the train split only** (`scripts/compute_feature_stats.py`). Per-utterance
CMVN was measured and rejected — it scored 0.41× versus the raw baseline.

### 4.4 Quantization — evaluated and removed

INT8 dynamic quantization was implemented and then deleted. Measured, it reduced
the checkpoint from 1.85 MB to 1.83 MB — about **1%**, not the 75% previously
claimed — because only `Linear` and `Conv1d` layers quantize while the `Conv2d`
trunk stays FP32. Grad-CAM also requires a backward pass. **Serving is FP32, and
`MODEL_PRECISION` reports `fp32`.**

### 4.5 Compute

Intel x86_64 CPU, 8 cores. MPS is unavailable (requires Apple Silicon).
Throughput ~93 samples/s end-to-end → ~11 min/epoch over the full train+dev
splits; a 20-epoch run is roughly 4 hours.

---

## 5. Evaluation

All figures below come from `results/eval_results_d42.json` and
`results/latency_results.json`. Scoring is full-utterance mean over 500 ms
windows, via the same `score_utterances()` used for the dev headline.

### 5.1 Headline

| Split | EER | Interpretation |
|---|---:|---|
| dev (A01–A06, **seen**) | **16.72%** | partly reflects memorization |
| **eval (A07–A19, unseen)** | **24.90%** | **generalization — the number to quote** |

Operating threshold at the pooled eval EER point: **0.3558**.

### 5.2 Per-attack EER on unseen attacks

| Attack | EER | | Attack | EER |
|---|---:|---|---|---:|
| A09 | 2.11% | | A16 | 28.24% |
| A08 | 8.26% | | A12 | 36.14% |
| A17 | 13.17% | | A14 | 39.01% |
| A19 | 15.69% | | A10 | 39.21% |
| A13 | 16.85% | | A07 | 43.69% |
| A11 | 19.43% | | | |
| A15 | 23.18% | | | |
| A18 | 23.20% | | | |

Detection varies by more than 20× across synthesis methods. Any single pooled
number conceals this, which is why the breakdown is reported.

### 5.3 Shortcut learning — found and mitigated

In the first honest evaluation, **A07 scored 60.15% and A10 scored 53.66% EER —
worse than chance.** The model was rating those fakes *below* real speech,
meaning it had learned the six training attacks' channel fingerprints rather than
synthesis artifacts. Adding randomized convolutive channel coloration broke the
shortcut:

| | before | after | Δ |
|---|---:|---:|---:|
| Pooled eval EER | 31.36% | **24.90%** | −6.46 |
| A07 | 60.15% | 43.69% | −16.46 |
| A10 | 53.66% | 39.21% | −14.45 |

Eleven of thirteen attacks improved. A17 and A19 regressed by ~1.5 points — the
in-distribution cost of out-of-distribution robustness, accepted knowingly.

### 5.4 Operating point — currently uncalibrated

Measured over 800 dev calls through the real serving path, at the shipped
thresholds (0.85 / 0.70 / 0.55):

> **44.5% of genuine callers are flagged** at some tier (9.2% escalate to
> `EMERGENCY`). Missed spoofs: 7.0%.

The thresholds were never derived from data. The measured trade-off curve:

| Threshold | Genuine callers flagged | Spoofs missed |
|---|---:|---:|
| 0.993 | 5% | 30.0% |
| 0.966 | 10% | 20.8% |
| 0.926 | 20% | 12.8% |
| *0.768 (current)* | *44.5%* | *7.0%* |

**This is the single largest barrier to production use.**

### 5.5 Streaming cost

The product scores one 500 ms chunk at a time; the evaluator scores whole
utterances. Measured on identical data: **chunk-level EER 22.73%** vs
**utterance-level 17.00%** — a structural **5.7-point** cost of streaming.

### 5.6 Latency

`results/latency_results.json` — CPU, 1 thread, 500 iterations, on the real
`process_chunk_sync` path.

| Path | P50 | P90 | P99 |
|---|---:|---:|---:|
| Score only (every chunk) | 8.87 ms | 10.48 ms | **14.02 ms** |
| + Grad-CAM (threat frames) | 28.24 ms | 30.60 ms | 37.37 ms |

Against a 500 ms budget this is **~36× real-time**. Percentiles are reported
rather than means because tail latency is what makes a live stream stutter.

### 5.7 Degenerate inputs

Silence, white noise, DC offset and a 1 kHz tone all fail the VAD gate, are not
scored, and return `GENUINE`. An earlier version returned a maximal threat score
on silence; that defect is fixed and covered by tests.

### 5.8 Not evaluated

- **No cross-dataset evaluation** (In-the-Wild, ASVspoof 2021 DF). Expect
  materially worse numbers.
- **No per-demographic evaluation.** Bias across accent, age or gender is
  unmeasured — see §6.
- **No evaluation on post-2019 synthesis systems.**
- **No evaluation under acoustic coupling** (loudspeaker → room → microphone).

---

## 6. Ethical considerations

| Risk | Status |
|---|---|
| **False rejection of genuine callers** | **Measured and currently severe: 44.5% flagged.** Must be calibrated before any deployment. |
| **Demographic bias** | **Unmeasured.** ASVspoof 2019 is not demographically balanced, and no per-group evaluation has been run. Do not assume parity. |
| **Adversarial evasion** | Unmeasured. No adversarial training or evaluation performed. |
| **Privacy** | Audio is processed in memory and not persisted. Inference is per-frame; only a 3-score window and a threat counter are retained per session. |
| **Open-set failure** | Inherent. The model can only learn attacks that existed when it was trained. |

**Recommendations.** Do not use as a sole gatekeeper. Calibrate thresholds
against the deployment population before use. Run a per-demographic fairness
audit before any production decision. Retrain as new synthesis systems appear.
Combine with independent signals (behavioral biometrics, device fingerprinting,
liveness) for defense in depth.

---

## 7. Maintenance

| Activity | Trigger |
|---|---|
| Retrain | New synthesis systems, or any change to the feature front-end |
| Recompute normalization constants | Any change to `SAMPLE_RATE`, `N_FFT`, `HOP_LENGTH`, `N_MELS`, `N_LFCC`, `APPLY_BANDPASS`, or `preprocess_chunk` |
| Recalibrate thresholds | After every retrain — they are outputs of evaluation, not constants |
| Update this card | After every retrain or architecture change |

**Authoritative companions:** [`../PROGRESS.md`](../PROGRESS.md) (status and full
defect list), [`../DECISION.md`](../DECISION.md) (why each choice was made),
[`../FLOW.md`](../FLOW.md) (execution flow).
