# ROADMAP — parked work, with everything needed to execute it later

> **How to use this document.** Each item below is self-contained: the measured
> evidence that motivates it, the exact files and flags involved, what success
> and failure look like, how to prove nothing else moved, and how to roll back.
>
> **Read `## Invariants` and `## Before you touch anything` first.** They are
> what stop a later change from quietly degrading a system that currently works.
>
> Parked deliberately, not forgotten. As of 2026-08-22 the priority is interview
> readiness (README, deployment, UI), not further measurement. These items
> matter for the academic review and for the two weakest claims in the project.

---

## Current state — the numbers any change is measured against

Captured 2026-08-22. If these no longer reproduce, **something already drifted
and that must be resolved before starting any item below.**

| | value | artifact |
|---|---:|---|
| Fused EER, unseen attacks (A07–A19) | **20.26%** | `results/fusion_equal_weights_eval.json` |
| d42 alone / d62 alone | 24.90% / 29.93% | same |
| Fusion gain, 95% paired-bootstrap CI | +4.64 [4.26, 4.99] | same |
| Clean (16 kHz, no codec) | 18.33% | `results/telephony_gap_fused.json` |
| 8 kHz narrowband only | 23.00% | same |
| G.711 μ-law only | 18.67% | same |
| Full telephony (8 kHz + G.711) | 23.00% | same |
| p50 / p99 latency, genuine call | 56.6 / 133.9 ms | `results/latency_fused_live.json` |
| Test suites | 17 suites, 151 tests | `tests/` |

Reference verdicts (corpus profile, fusion on):

```
YOUR VOICE (direct)   GENUINE      0.1855
Sarvam raw #1         SUSPICIOUS   0.1902     <- 0.003 above threshold; marginal
Sarvam raw #2         SUSPICIOUS   0.2543
Human1 (room)         SYNTHETIC    0.3651     <- false positive, see item 1
Human2 (room)         EMERGENCY    0.5412     <- false positive, see item 1
ElevenLabs 1/2 (room) GENUINE      0.166/0.124 <- false negative, unreachable
```

---

## Before you touch anything

```bash
# 1. server on the configuration everything above was measured under
FUSION_ENABLED=1 CHANNEL_PROFILE=corpus python -m uvicorn backend.main:app --port 8000

# 2. confirm the starting point still reproduces
python scripts/behaviour_baseline.py --check

# 3. confirm the tests are green
for t in tests/test_*.py; do python "$t"; done
```

If step 2 does **not** print `IDENTICAL`, stop. Something changed since this
document was written, and the numbers above are no longer the baseline.

After any change, re-run step 2. It reports **configuration drift separately
from behavioural drift** — changing a profile legitimately moves every verdict,
and that is an intended change, not a regression. Judge behavioural diffs
against what you intended to change.

To accept a new behaviour deliberately: `--capture`, and say in the commit why.

---

## Invariants — do not break these while doing anything below

1. **Both paths share one engine.** `POST /api/v1/analyze` and
   `WS /ws/v1/firewall` must score with the same models, aggregate with the same
   accumulator, and classify with the same function. They diverged once in three
   independent ways (D7.10) and again for Grad-CAM alone (D7.23). Any change to
   one path is a change to both.
2. **Reported == applied.** `/config` must publish the thresholds that actually
   decide. A threshold that is reported but not applied is how D1.2 happened.
3. **A threshold is meaningless without its score scale.** Fused and
   single-model scores live on different distributions (D7.8). Never move a
   number from one ladder to the other.
4. **Never calibrate on dev.** Three independent instances — D7.5 (fusion
   weights), D7.7 (feature normalization), D7.8 (thresholds) — found dev and
   eval disagree on this task, and dev loses every time.
5. **Augmentation is training-only.** `backend.audio.augment_chunk` must never
   be reached by serving or evaluation. Augmenting either measures the
   augmentation.
6. **Missing evidence fails closed.** Below the evidence minimum the verdict is
   `INSUFFICIENT_EVIDENCE`, never GENUINE (D7.19).
7. **Serving stays FP32.** Grad-CAM needs a backward pass.

---

## Item 1 — Reverb augmentation (D6.4)

**Cost:** ~6 h unattended · **Changes model weights: yes** · **Priority: do this first, it is free**

### Why

The model has never seen reverberant *bonafide* speech, so real humans recorded
in a room fall outside the region it learned and drift toward spoof. Measured:

```
Human1 (room, real person)   0.3651  -> SYNTHETIC
Human2 (room, real person)   0.5412  -> EMERGENCY
```

`AUG_REVERB_PROB` is implemented, has 7 passing tests in `tests/test_reverb.py`,
and has **never been switched on** — it is still `0.0` in `backend/config.py:331`.

### What to do

Set `AUG_REVERB_PROB` to a non-zero probability (start around 0.3–0.5;
probabilistic, not always-on — a detector that only works on reverberated audio
is a different failure) and retrain. Keep every other hyperparameter fixed so
the comparison is clean.

### Expected outcome

Humans-in-a-room should fall toward the ~0.16 where clean genuine speech sits,
while Sarvam-in-a-room stays near 0.60. Today the gap between the highest real
human (0.5412) and the lowest Sarvam (0.6012) is **0.06** — real but thin.

### What failure looks like

- Eval EER on A07–A19 **rises** — the augmentation cost generalisation. Keep the
  old checkpoint; report the negative result. This has happened before (D7.7).
- Humans drop but Sarvam drops with them — no separation gained.

### Rollback

Keep `weights/detect_synth.d42.pth` and `.d62.pth` untouched until the new run
is evaluated and beats them on eval EER. Fusion members are named in
`FUSION_CHECKPOINTS`; nothing switches until that list changes.

### Honest limit

This helps the **microphone demo**, which is **not in the problem statement**.
It will not help ElevenLabs-through-air: that failure is information
destruction, not distribution shift, and no augmentation recovers artifacts the
speaker-and-air path physically deleted.

---

## Item 2 — Measure a genuinely lossy codec (GSM 06.10)

**Cost:** ~2 h, inference only · **Changes model weights: no** · **Priority: highest value for the thesis**

### Why — this is the real hole in the USP

The problem statement claims robustness to *"8 kHz bandwidth limitations **and
lossy codec compression**."* The measured split says otherwise:

```
clean                         18.33%
8 kHz narrowband only         23.00%   <- costs 4.67 points
G.711 μ-law only              18.67%   <- costs 0.33 points
full telephony (8 kHz+G.711)  23.00%   <- identical to 8 kHz alone
```

**The codec contributes essentially nothing.** G.711 is the mildest codec in
telephony — measured distortion 1.3% at 2× compression, versus GSM 06.10 at
**22.2% at 9.7×**. So what is currently proven is *narrowband* robustness. The
compression half of the claim is untested because it was tested with something
that barely compresses.

### What to do

`GSM610` is **already available** through libsndfile — no new dependency:

```python
import soundfile as sf
sf.write(path, x, 8000, format="WAV", subtype="GSM610")   # encode
y, sr = sf.read(path)                                      # decode
```

Add it as a condition in `measure_telephony_gap.py` alongside the existing four.
Same utterances, same weights, only the channel varies — do not change the
methodology, it is the reason the existing table is credible.

### Expected outcome

Unknown, and that is the point. **Report whatever it is.** A bad number is a
real finding: *"a detector trained on G.711 degrades to X% under a 13 kbps
parametric codec"* is publishable and honest. Hiding it is not.

### Honest naming

GSM 06.10 is **not AMR** — it is GSM Full Rate, the predecessor. Same family
(parametric, mobile), and the honest available proxy. Say "GSM Full Rate
(13 kbps parametric)" and note AMR proper needed an external library.

### Follow-on (optional, ~6 h)

If the number is bad, add GSM to the training augmentation chain and retrain.
That would upgrade the claim from *narrowband-robust* to genuinely
*telephony-codec-robust*. Treat as a separate item with its own baseline check.

---

## Item 3 — Bootstrap CI on the telephony measurement

**Cost:** ~1 h · **Changes model weights: no** · **Priority: cheapest credibility on the list**

### Why

The fusion result — a *secondary* claim — carries a 95% paired-bootstrap CI of
[4.26, 4.99]. The telephony result — the **headline** claim — rests on 300
utterances per class with **no interval at all**.

An examiner who notices that the lesser claim is more rigorously supported than
the central one will wonder what else was not checked.

### What to do

`compare_evals.py:43` already implements `bootstrap_eer_ci(labels, scores,
n_boot, seed, alpha)` — percentile bootstrap, resampling each class
independently. Apply it to each of the conditions in `measure_telephony_gap.py`
and write the intervals into `results/telephony_gap_fused.json`.

### What failure looks like

The intervals for "clean" and "full telephony" **overlap**. That would mean the
1.25× degradation is not statistically distinguishable at n=300 — in which case
the honest response is to raise n, not to drop the interval.

### Then

Update the README results table and `REVIEW_SLIDES.md` with the intervals.

---

## Item 4 — Aggregate Grad-CAM: evidence the artifact claim

**Cost:** ~3 h · **Changes model weights: no** · **Priority: speaks to the project's own name**

### Why

The brief says Detect-Synth distinguishes speech *"by identifying **Neural
Vocoder Artifacts**."* What exists today is a model that **discriminates**, plus
per-clip attribution maps. Nothing shows the model attends to vocoder artifacts
specifically rather than to some other cue that happens to separate the classes.

The headline mechanism of the entire project is currently a framing, not a
finding.

### What to do

`backend/model.py` already exposes `gradcam_cells(model, input_tensor)`
returning a normalized 32×15 grid. Sum those grids across a few hundred spoof
clips and a few hundred bonafide clips, normalize, and compare the two mean
maps. Plot both plus their difference.

### Three outcomes, all reportable

1. **Attribution concentrates in a consistent band** → the artifact claim is
   evidenced rather than asserted. The project's headline becomes demonstrated.
2. **It concentrates somewhere unexpected** → a genuine finding, and more
   interesting than confirming the obvious. Note: a single chunk inspected
   during D7.20 showed mass in the **low-frequency** rows, contrary to the
   conventional "artifacts live up high" story. One chunk proves nothing, which
   is exactly why this aggregation is worth running.
3. **Diffuse, no structure** → report that the model discriminates without a
   localizable artifact signature. That is honest and still a result.

### Caution

Grad-CAM shows what the model *used*, not what is *there*. Phrase conclusions as
"the model attends to X", never "X is the artifact."

---

## Explicitly not doing — and why

Recorded so these are not re-proposed later.

| rejected | reason |
|---|---|
| Correction/retraining feedback loop | Requires an operator marking verdicts wrong. This system has no users. Infrastructure for a fictional actor. |
| RBAC | One class of user. A permission matrix for one role guards nothing. |
| Redis | Nothing to cache — every inference is on unique audio. |
| Message queue | Real-time is synchronous by definition; a 500 ms frame cannot be answered later. |
| Spark / Kafka | 71,237 utterances fits on a laptop. Not big data. |
| Postgres | Single-writer, few rows per call. SQLite is the right size (D8.4). |
| wav2vec2 / WavLM front-end | The single biggest accuracy lever in the field, and it needs GPUs that are not available. Worth being able to *say*; not worth attempting. |
| Microservices | Backend + frontend is already the correct split. |

---

## Suggested order

1. **Item 1** first — it costs sleep, not working time, and it is the only item
   that changes the model.
2. **Item 2** next — it closes the genuine hole in the headline claim.
3. **Item 3** — one hour, hardens the central result.
4. **Item 4** — the most interesting, and the one that speaks to the project's
   own title.

Items 2–4 are measurement only. None requires retraining, and none can degrade a
working system as long as `scripts/behaviour_baseline.py --check` is run before
and after.
