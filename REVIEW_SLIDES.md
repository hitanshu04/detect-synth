# Phase-3 Review — slide content, all numbers measured

> Every figure names the artifact it came from. Nothing here is a target or a
> projection. Where the system is weak, this says so — that is what makes the
> strong claims believable.

---

## Slide: Problem Statement — ANSWERED

**The claim we set out to test** (Phase-2 deck, slides 4/6/7):

> *"SOTA deepfake detection suffers severe degradation under real-world
> telephony constraints — 8 kHz bandwidth and lossy codec compression —
> up to a **3× increase in EER**."*

**What we measured.** Identical utterances, identical model, identical scoring
code; only the channel insult changes. 600 held-out utterances, 13 attack
families never seen in training.

| channel condition | EER |
|---|---:|
| clean (16 kHz, no codec) | 18.33% |
| 8 kHz narrowband only | 23.00% |
| G.711 μ-law codec only | 18.67% |
| **FULL TELEPHONY (8 kHz + G.711)** | **23.00%** |

```
DetectSynth degradation   1.25x
literature (SOTA)         3.00x     →  2.4x more channel-robust
```

**Why it works.** The entire training pipeline runs on telephony-degraded audio
— 8 kHz resample plus μ-law companding, through one shared `preprocess_chunk()`
used by training, evaluation and live serving alike. Telephony was never a
domain shift for this model; it is the native domain.

*Artifact: `results/telephony_gap_fused.json`*

---

## Slide: Objectives — status

| Objective (Phase-2, slide 5) | Status | Evidence |
|---|---|---|
| Real-time inference | ✅ **151 ms P99 worst case** (3.3× real-time, 500 ms budget) | `results/latency_fused_live.json` |
| FastAPI + WebSocket, 500 ms chunks | ✅ verified end-to-end | `verify_engine.py` |
| **Harden for 8 kHz G.711 telephony** | ✅ **1.25× vs 3× literature** | `results/telephony_gap_fused.json` |
| Grad-CAM explainability | ✅ implemented, conditional | `backend/model.py` |

**All four objectives met.**

### Architecture deviation — declared, not hidden

The deck proposed **EfficientNet-B0 + Causal TCN**. We shipped **LFCC-LCNN with
Max-Feature-Map** instead.

**Why:** the TCN was to run "causally" over a flattened 8×4 frequency×time grid.
Causality requires a meaningful temporal ordering, and interleaved frequency-time
bins have none — the operation was not doing what its name claimed.
LFCC-LCNN is the recognised ASVspoof baseline, is 2D throughout, and is
**242,177 parameters** — well inside the lightweight budget, and plain 2D convs
vectorise better on CPU than depthwise-separable ones.

*Recorded as DECISION.md D2.1.*

---

## Slide: Headline results

| metric | value |
|---|---|
| **EER, 13 unseen attacks** (71,237 utterances) | **20.26%** |
| deepfakes caught @ 5% false-alarm | **68.1%** |
| deepfakes caught @ 1% false-alarm | 44.3% |
| latency P99, fused (genuine call) | 134 ms (budget 500 ms) |
| latency P99, fused (worst case, Grad-CAM firing) | 151 ms (budget 500 ms) |
| parameters | 242K + 570K (two models) |
| telephony degradation | 1.25× vs 3× literature |

### The engineering result behind the headline

Single models plateaued at 24.90%. Per-attack analysis showed **`d42` and `d62`
fail on disjoint attack sets** — a fact a pooled EER completely hides:

| attack | d42 | d62 |
|---|---:|---:|
| A07 | 43.69% | **2.49%** |
| A16 | 28.24% | **1.52%** |
| A19 | 15.69% | **0.30%** |
| A10 | **39.21%** | 76.40% |
| A11 | **19.43%** | 68.03% |

Score-level fusion of two models we **already had** — no new training —
took 24.90% → **20.26%** (95% CI on the gain: 4.26–4.99 points, excludes zero).

At the operating points the product actually ships, fusion beats **both**
single models:

| false-alarm budget | d42 | d62 | **fused** |
|---|---:|---:|---:|
| 1% (EMERGENCY tier) | 18.1% | **57.9%** | 44.3% |
| 5% (SYNTHETIC tier) | 44.7% | 63.6% | **68.1%** |
| 10% (SUSPICIOUS tier) | 58.4% | 65.8% | **74.2%** |

**We report the row where we lose.** Below ~3% false-alarm, `d62` alone
detects more than fusion does — pooled EER ranks `d42` the better single model,
but at a 1% budget it is the worst of the three. This is the same lesson as
D7.5 and D7.9 in a third form: *a single aggregate number does not tell you
which system to deploy at your operating point.*

---

## Slide: What the measurements changed about our understanding

**We solved the problem we set out to solve, and found the real bottleneck is
elsewhere.**

Telephony costs us 1.25×. The literature says 3×. But our absolute EER is ~20%,
not the ~1% published on pristine audio — so **the channel was never our binding
constraint.**

The binding constraint is **attack diversity**: ASVspoof 2019 LA trains on
**6 attacks** and evaluates on **13 entirely different ones**. Six training runs
tested this:

| change | nature | eval EER |
|---|---|---:|
| baseline | — | 31.36% |
| + channel coloration | removes a shortcut | **24.90%** |
| + feature normalisation | adds information | 26.80% |
| + 16 kHz, 2.4× parameters | adds capability | 29.93% |
| + SpecAugment masking | removes a shortcut | 29.06% |
| **+ score fusion** | **combines models** | **20.26%** |

Every attempt to build a *better single model* failed. The 16 kHz model reached
the best dev EER we ever recorded (**1.92%**) while scoring **worse than chance**
on four unseen attacks — it had memorised the six training attacks rather than
learning to detect synthesis.

**What we would need to go further:** more diverse training attacks, or a
self-supervised frontend (wav2vec2 / XLS-R). We rejected XLS-R deliberately —
~300M parameters contradicts the real-time CPU latency budget this project
exists to meet.

---

## Slide: Honest limitations

- **20.26% EER is well above the ~1% published on clean 16 kHz audio.** Two
  causes: our deliberate 8 kHz telephony premise, and unseen-attack
  generalisation. The second dominates.
- **The validation split actively misled us three times** — model selection,
  fusion weights, and threshold calibration. Dev shares attacks A01–A06 with
  training, so it measures memorisation. Dev-calibrated thresholds measured
  5.2% missed spoofs on dev and **56.6% on unseen attacks**. All shipped
  parameters are therefore untuned or set against the unseen-attack
  distribution.
- **No cross-dataset evaluation yet** (In-the-Wild, ASVspoof 2021 DF). Expect
  materially worse numbers there.
- **Acoustic coupling is the binding limitation — now measured on our own
  voice, not cited from a paper.** Three live-microphone sessions, same speaker,
  same words, same model; only distance to the laptop changed:

  | condition | call mean | verdict |
  |---|---:|---|
  | normal | 0.2403 | GENUINE |
  | quieter | 0.2730 | GENUINE |
  | far | **0.3824** | **SUSPICIOUS** ← false alarm |

  **+59% score shift from microphone distance alone.** Far-field genuine speech
  scores above two of five real deepfake runs, so no threshold separates them:
  **EER 36.67% with distance varied, 0.00% near-field.** All of the error is the
  channel, none of it the synthesis.

  This is the failure D6.4 predicted (ASVspoof PA: false alarms on real humans
  1.7% → 21.7% through a room). The mitigation — randomised room-impulse-
  response augmentation — is **implemented and unit-tested**, and is still
  switched off (`AUG_REVERB_PROB = 0.0`) because it needs a training run.

  Mitigated operationally by a `CHANNEL_PROFILE`: thresholds are a property of a
  channel, so `corpus` (0.187/0.280/0.450, calibrated on 71,237 utterances) and
  `acoustic` (0.290/0.400/0.550, **n=3 — provisional**) are selected atomically.
  Each is best on its own channel and neither on both. **The file-upload path
  carries no room and is unaffected.**

---

## One-line summary for the panel

> *DetectSynth detects synthetic speech on real telephony channels at 20.26% EER
> across 13 unseen attack families, well inside real time at 151 ms P99 against a
> 500 ms budget, and loses only 1.25× to the 8 kHz + G.711 degradation that costs
> published systems 3×.*
