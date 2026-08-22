# EXECUTION FLOW — DetectSynth

> **Purpose.** How execution *actually* travels through this codebase — entry
> points, startup order, and the exact function-call chain for each request
> path. Plus a running ledger of **which parts of the code AI changed** (this
> session and across the whole cycle). Read this before touching anything; it is
> the map. Kept in sync as the code changes.
>
> **Status note.** Sections marked 🔧 describe code that is scheduled to change
> in a later phase (e.g. the model architecture in Phase 2, the preprocessing
> unification in Phase 1). They document *what exists today* so we can see what
> we're changing and why.

---

## 1. The 10,000-ft view

DetectSynth is a **client → WebSocket → ML pipeline → verdict** system, plus a
file-upload side path and a training pipeline. Three independent "programs" live
in this repo:

| Program | Entry point | Purpose |
|---|---|---|
| **Inference server** | `backend/main.py` (`python -m backend.main`) | Serves live + file detection |
| **Frontend** | `frontend/app/page.tsx` + `useDetectSynthStream.ts` | Captures mic audio, streams it, renders verdicts |
| **Trainer** | `backend/train.py` (`python -m backend.train`) | Produces `weights/detect_synth.pth` |

The shared foundation every program imports is **`backend/config.py`** (the
`Config` dataclass) — it is the root of the dependency graph.

```
config.py  ──┬──►  features.py   (spectral extraction params)
             ├──►  model.py      (architecture dims)
             ├──►  train.py      (optimizer/hyperparams)
             └──►  main.py       (thresholds, server limits)
```

---

## 2. Server startup order (`backend/main.py`)

```
python -m backend.main
  └─ __main__ block (main.py:2248)
       ├─ lsof/kill any zombie process on :PORT         (main.py:2260)
       └─ uvicorn.run("backend.main:app", …)            (main.py:2274)
            └─ FastAPI app created (main.py:1268) with lifespan=lifespan
                 └─ lifespan() startup (main.py:1111)
                      ├─ Config.from_env()               → env/.env override defaults (D1.2)
                      ├─ load_vad_model()                (main.py:916)
                      │     └─ torch.hub silero-vad, else None → energy fallback
                      │        [cached into the image at build time — D8.9]
                      ├─ if FUSION_ENABLED: FusionEngine(...)   (main.py:1153)
                      │     ├─ one FusionMember per checkpoint, each with its
                      │     │  own Config + sidecar-verified strict load (D5.4)
                      │     ├─ verdict ladder swapped to the FUSED scale (D7.8)
                      │     └─ SAMPLE_RATE raised to the ensemble's wire rate
                      │        so /config stays consistent by construction
                      ├─ model / feature_engine ← the wire-rate fusion member,
                      │     REUSED not reloaded (a fresh build matches no
                      │     checkpoint on disk); exists so Grad-CAM has one
                      │     concrete model to attribute to
                      ├─ load_model(config)              (main.py:1003)
                      │     └─ single-model path only, when fusion is off
                      ├─ CallHistory(config.DB_PATH)     (storage.py — D8.4)
                      │     └─ SQLite schema + indexes; disabled if DB_PATH empty,
                      │        and degrades rather than raising
                      └─ _server_state = ServerState(…)  [global singleton]
```

**Fusion failure is non-fatal.** If a member checkpoint or its sidecar is
missing, the `except` at main.py:1193 logs loudly and falls back to
single-model serving — a working detector at lower accuracy beats a server
that refuses to start. `/health` reports `scoring.mode` so the degradation is
visible rather than silent. D8.9 is the case where that mattered: on a host
without the `weights/` bind mount, this path served **randomly initialised
weights** while reporting healthy.

After startup, `_server_state` is a **read-only singleton** shared across all
connections. Per-connection mutable state lives in `SessionState`
(main.py:167).

---

## 3. Request path A — live WebSocket (the "firewall")

**Endpoint:** `@app.websocket("/ws/v1/firewall")` → `firewall_websocket()` (main.py:2080)

Wire format is **not fixed** — it follows the scoring engine. Single-model:
8 kHz / 4000 samples. Fused: the ensemble's required rate, currently 16 kHz /
8000 samples. The browser reads `sample_rate` from `/config` rather than
assuming (D6.5), so the two cannot drift apart.

```
Browser mic ─(int16 PCM, SAMPLE_RATE, 500ms frames)─► WS
  firewall_websocket()                         (main.py:2080)
   ├─ capacity check (MAX_CONNECTIONS)
   ├─ accept(); session = SessionState()
   └─ loop:
        ├─ receive_bytes()  (idle-timeout guarded)
        ├─ max-session-duration check
        ├─ validate_frame()                     size/parity vs EXPECTED_FRAME_BYTES
        └─ await asyncio.to_thread(process_chunk_sync, …)   ← blocking ML off event loop
             └─ process_chunk_sync()            (main.py:587)
                  1. np.frombuffer → torch → /32768         (int16 → [-1,1])
                  2. fit_length() to CHUNK_SAMPLES           (deterministic grid for VAD)
                  3. VAD on RAW audio: silero or energy_vad_fallback()
                     └─ is_speech = speech_prob >= config.VAD_THRESHOLD   (D1.2)
                  4. if is_speech: preprocess_chunk() — SHARED chain (backend/audio.py)
                  5. SCORE:
                       fused    → fusion.score(audio)   z-normalised sum of members
                       single   → feature_engine → model(features)   (torch.no_grad)
                  6. session.observe_speech_score(raw, config)        (main.py:282)
                       └─ call_score_sum / call_speech_chunks / peak / strong(>0.5)
                          / call_window — the CALL-level evidence (D7.9)
                  7. consecutive_threats + longest_threat_run bookkeeping   (D8.6)
                  8. smoothed = median(score_window)
                  9. classify_verdict(raw, smoothed, consec, config)   per-chunk view
                 10. classify_call_verdict(call_mean, session, config) (main.py:370)
                       ├─ below CALL_MIN_SPEECH_CHUNKS → INSUFFICIENT_EVIDENCE,
                       │  written to session.shown_tier so the audit trail
                       │  records what was actually shown (D7.19 + D8.6)
                       └─ else: tier ladder + escalation hysteresis, asymmetric
                          (de-escalate freely, escalate only after N consecutive)
                 11. gradcam_for_call(...) — renders ONLY when the CALL verdict is
                     not GENUINE/INSUFFICIENT_EVIDENCE (D7.18/D7.23). It is NOT
                     gated on a per-chunk score threshold; that gate fired on real
                     humans and never on flagged calls — explanation and decision
                     were anti-correlated.
                 12. build JSON response dict (same call_evidence contract as the
                     file path — 13 keys, no asymmetry — D8.6)
        └─ websocket.send_json(response)

  on disconnect (finally):
   └─ history.record_call(...)  ONE transaction, at teardown        (D8.4)
        └─ writing per chunk would put disk I/O inside the 500 ms budget
```

**Key concurrency fact:** the event loop never blocks on PyTorch — every
`process_chunk_sync` runs in a thread via `asyncio.to_thread`, so one slow
inference can't stall other connections. (Interview-relevant: this is *the*
reason the server can claim real-time behavior under concurrency.)

**Why a verdict is about the CALL, not the chunk.** Genuine callers average
0.113–0.169 over a call but spike to 0.774. A spike-driven ladder fired
EMERGENCY on real humans. Every accuracy figure in this project aggregates a
whole utterance by mean; the product now does the same (D7.9).

---

## 4. Request path B — file upload

**Endpoint:** `@app.post("/api/v1/analyze")` → `analyze_file()`

```
POST multipart file
  analyze_file()                                [needs python-multipart — D0.3]
   ├─ require_api_key() / enforce_rate_limit()   off by default (D8.3)
   ├─ extension allow-list (.wav/.mp3/.flac/.ogg/.m4a)
   ├─ STREAMING read in 1 MB pieces, aborting past MAX_UPLOAD_BYTES → 413
   │    (it used to `await file.read()` the whole body with a size FLOOR and
   │     no ceiling — one request could exhaust the container — D8.2)
   └─ await asyncio.to_thread(analyze_audio_file_sync, …)
        └─ analyze_audio_file_sync()            (main.py:1655)
             1. decode_audio_bytes()             (main.py:1592)
                  cascade: soundfile buffer → temp file → ffmpeg/afconvert
                  (libsndfile aborts on damaged trailing MP3 frames and cannot
                   open AAC at all; every demo .mp3/.m4a used to 500 — D7.17)
                  failure → AudioDecodeError → HTTP 415, never a 500
             2. mono → resample to config.SAMPLE_RATE (follows fusion, as above)
             3. chunk FIRST into 500ms slices, THEN preprocess_chunk() per chunk
                (per-chunk rms = skew-parity with live; whole-file norm differs)
             4. per chunk: VAD gate → fusion.score / model → raw_score
                → session_for_file.observe_speech_score(...)
                  ── the SAME accumulator object the live path uses
             5. classify_call_verdict(call_mean, session_for_file, config)
                  ── the SAME function, so the two paths cannot disagree
                     by construction (D7.10)
             6. gradcam_for_call(...) — same verdict-tied rule as live (D7.23)
             7. history.record_call(source="file", ...)                  (D8.4)
             8. return aggregated JSON — call_evidence carries the SAME 13 keys
                as the live path, including provisional_score / peak_score /
                strong_chunks / strong_fraction, which it silently omitted
                until D8.6 (the console hardcoded zeros for uploads as a result)
```

> **Path parity is about the CONTRACT, not just the verdict.** The two paths
> diverged three independent ways in D7.10, again for Grad-CAM alone in D7.23,
> and again on five `call_evidence` keys in D8.6. `scripts/behaviour_baseline.py`
> now compares upload-vs-stream **in the same run** — it previously compared each
> path only against its own history, so both could agree with their past while
> disagreeing with each other.

> ✅ **Preprocessing skew RESOLVED (Phase 1A, D1.1).** All three paths now end on
> the identical shared tail `backend.audio.preprocess_chunk → features`:
> - **Live (A):** fit → **VAD gate** → `preprocess_chunk`
> - **File (B):** chunk → `preprocess_chunk` (per chunk)
> - **Train (`train.py`):** resample → `augment_chunk` (train-only) → `preprocess_chunk`
>
> `preprocess_chunk` = `[bandpass?]→µ-law→rms→pre-emphasis→fit→clamp` (deterministic,
> bandpass default-off). Train-only stochastic augmentation (packet dropout +
> noise) lives in `augment_chunk`, applied *before* the shared tail. Proven
> identical by `tests/test_preprocessing_skew.py` (waveform + feature level).

> ✅ **Config SSOT RESOLVED (Phase 1B, D1.2).** `classify_verdict`, the VAD gate,
> and both threat-increment sites now read thresholds from `Config` — reported ==
> applied. Config defaults set to the values the code actually applied (so
> behavior is unchanged; only the reported numbers became truthful).
> `MODEL_PRECISION="fp32"` (truth). CORS from config (never wildcard+creds).
> `Config.from_env()` makes ops knobs env-overridable; frontend URLs from
> `NEXT_PUBLIC_WS_URL`/`NEXT_PUBLIC_API_URL`. Proven by
> `tests/test_config_ssot.py` (6/6). One intentional change: live/file
> threat-increment unified to `THREAT_INCREMENT_THRESHOLD=0.60`.

---

## 5. The model ✅ (Phase 2 — now LFCC-LCNN)

**`backend/model.py` → `DetectSynthNet.forward()`** — LFCC-LCNN with
Max-Feature-Map (replaced the EfficientNet→TCN hybrid; see DECISION.md D2.1):

```
features [B,2,64,32]  (Log-Mel ⊕ LFCC, stays a genuine 2D freq×time image)
  └─ conv5×5→MFM→pool→BN            → [B,48,32,16]
  └─ conv1×1→MFM (NIN)→BN           → [B,48,32,16]
  └─ conv3×3→MFM→pool→BN            → [B,64,16, 8]
  └─ conv1×1→MFM (NIN)→BN           → [B,64,16, 8]
  └─ conv3×3→MFM                    → [B,32,16, 8]   ← Grad-CAM target (last spatial MFM)
  └─ pool→BN                        → [B,32, 8, 4]
  └─ flatten → FC→MFM→BN→Dropout(0.3) → ┬─ FC → Sigmoid        → score ∈ [0,1]   (default, BCE)
                                        └─ OCAngularLayer      → cos θ ∈ [-1,1]  (D7.3, opt-in)
                                              └─ (1-cos)/2     → score ∈ [0,1]
```

**Two possible output heads, one serving contract (D7.3).** Everything up to and
including `Dropout` is shared and produces the *embedding*. Only the final stage
differs:

| | BCE (default) | one-class (`--oc-softmax`) |
|---|---|---|
| head | `Linear(64,1) + Sigmoid` | `OCAngularLayer(64)` → cos θ |
| params | 242,177 | **242,176** (bias dropped) |
| trained against | `nn.BCELoss` | `OCSoftmaxLoss` on raw cos θ |
| `forward()` returns | score ∈ [0,1] | `(1-cos)/2` ∈ [0,1] |

`forward()` returns a [0,1] synthetic score **either way**, so smoothing,
thresholds, verdicts and the frontend are untouched by the objective switch. The
remap is strictly order-reversing, so **EER is mathematically unchanged** by it.

⚠️ **The trap this design had to avoid.** The loss is defined on raw `cos θ`;
EER needs the remapped score. Feeding the loss `(1-cos)/2` would halve the
effective scale and shift both margins — **the loss would still descend and
nothing would error**. `train._forward_for_loss()` returns both tensors
explicitly so the train and eval loops cannot drift apart on it.

- **MFM** = split conv output's `2N` channels into two halves, element-wise
  `max` → `N`. Maxout-with-2-pieces: halves dimensionality (model is **242K
  params**) and acts as a learnable feature selector that suppresses flat
  background and keeps sparse vocoder artifacts. Defined once as
  `MaxFeatureMap` (§1 of model.py); reused for conv maps and the FC vector.
- **No fake temporal axis.** The old design flattened `8×4` into a 32-step line
  and ran a "causal" TCN over it — causality over interleaved freq×time is
  meaningless. LCNN keeps 2D throughout.
- **CPU-appropriate.** Plain 2D convs vectorize well on CPU (the only target,
  D0.5); EfficientNet's depthwise-separable convs did not.

`conditional_gradcam()` registers hooks on `model.gradcam_target_layer` (the
last spatial MFM, emitting a `[B,32,16,8]` map) and runs a backward pass **only**
when score ≥ `config.GRADCAM_THRESHOLD` (cost-saving). Requires FP32 (backward
pass) — this is why serving is FP32, not INT8 (see DECISION.md D1.2/D2.1).
Widths are `Config` §3: `LCNN_CH1=48`, `LCNN_CH2=64`, `LCNN_CH3=32`,
`LCNN_FC_DIM=64`. Proven by `tests/test_model_lcnn.py` (7/7).

**`backend/features.py` → `TelephonyFeatureFusionEngine.forward()` (features.py:197):**
```
waveform [4000]
  ├─ MelSpectrogram(n_mels=64, n_fft=512, hop=128) → log → [64,32]     (Branch A)
  └─ LFCC(n_lfcc=40) → interpolate → [64,32]                           (Branch B)
  → stack → [2,64,32]
  → per-channel normalization  (x - FEATURE_NORM_MEAN) / FEATURE_NORM_STD   ← D5.1
  → [2,64,32]
```

**Why that last step exists (D5.1).** Branch A and Branch B leave torchaudio on
incomparable scales — measured over the train split, Log-Mel std ≈ 5.15 vs LFCC
std ≈ 72.21 (raw LFCC reaches −1131). Both then enter the **same** first
`Conv2d`, which sees them through one shared weight tensor, so the larger-scale
branch wins by default. The trained d42 model never compensated
(`‖W_mel‖/‖W_lfcc‖ = 0.954`, where ≈ 22.5 was needed), leaving Log-Mel at **4.1%
of layer-1 signal — even though it carries 3.4× more class information**
(Fisher 7.82 vs 2.31). `BatchNorm` cannot repair it: the first `BatchNorm2d` runs
after `conv → MFM → pool`, once the channels are already mixed.

Normalizing here, before the tensor reaches the model, measured **2.05× more
class information at layer 1** and moved Log-Mel's share to **37.6%**.

The constants are **fixed** (from `Config`, train-split provenance via
`scripts/compute_feature_stats.py`) — *not* per-utterance statistics. That
matters twice: per-utterance CMVN measured 0.41× (worse), and it would have
reintroduced the train/serve skew that §3/§4 eliminate by construction. Because
the transform is a fixed affine, all three callers stay byte-identical.
Set `APPLY_FEATURE_NORM=False` to reproduce pre-D5.1 features exactly (needed to
evaluate the d42 checkpoint on its native distribution).
Proven by `tests/test_feature_norm.py` (6/6).

---

## 5b. Training flow (`backend/train.py`) — where every recent decision lives

§2–§4 document *serving*. This documents *training*, which is a different path
and is where D4.2, D6.4, D7.1 and D7.3 all act. **Nothing here runs at serving
time.**

```
ASVspoof FLAC (16 kHz)
  │
  ├─ ASVspoofDataset.__getitem__                          (train.py §3)
  │    ├─ load utterance
  │    ├─ random 500 ms crop        ← augmentation-by-sampling; a different
  │    │                              window every epoch
  │    ├─ REPEAT-pad if too short   ← ⚠️ was zero-pad: 78.9% of bonafide vs
  │    │                              70.4% of spoof are shorter than the
  │    │                              window, so silence became a LABEL CUE.
  │    │                              d61 measured 82.50% EER — worse than
  │    │                              chance. Fixed → 10.00%.
  │    └─ augment_chunk(...)                              (audio.py)
  │         ├─ 1. room reverb        p=AUG_REVERB_PROB   ← D6.4, demo channel
  │         │      synthetic RIR, RT60∈[0.15,0.60]s, DRR∈[0,15]dB
  │         │      ORDERED FIRST: a room acts on the source, before any
  │         │      channel/codec stage downstream of it
  │         ├─ 2. channel coloration  up to 3 peaking-EQ biquads  ← D4.2
  │         │      THE ONLY CHANGE THAT EVER IMPROVED EVAL EER (31.36→24.90):
  │         │      removes the fixed-channel shortcut
  │         ├─ 3. packet dropout      10–50 ms zeroed slices
  │         └─ 4. additive noise      SNR ∈ [10, 40] dB
  │
  ├─ DataLoader (class-balanced sampler; EER is prior-independent so the
  │              metric needs no reweighting — only the gradient does)
  │
  ├─ preprocess_chunk → 8 kHz → μ-law                     (audio.py, SHARED
  │                                                        with serving — this
  │                                                        is what makes
  │                                                        train/serve skew
  │                                                        impossible, D1.1)
  ├─ TelephonyFeatureFusionEngine  → [B,2,64,32]          (features.py)
  │    └─ per-channel norm  (D5.1; OFF for d42/d71 via --no-feature-norm)
  │
  ├─ spec_augment(...)   p=AUG_SPEC_MASK_PROB             ← D7.1, TRAIN-ONLY
  │      ├─ 2 frequency masks, width ~ U[0,16] of 64 bins
  │      ├─ 1 time mask,       width ~ U[0, 8] of 32 frames
  │      ├─ filled with the PER-CHANNEL MEAN, not zero — with norm OFF, zero
  │      │  sits outside the data range and would inject a hard synthetic
  │      │  edge, i.e. a brand-new shortcut
  │      └─ drawn PER SAMPLE — one mask per batch would collapse diversity
  │         to a single draw per step
  │
  ├─ model.forward / forward_cos                          (model.py §5)
  ├─ loss:  BCELoss(score)   |   OCSoftmaxLoss(cos θ)     ← D7.3
  └─ AdamW + cosine schedule (warmup 5, MAX_EPOCHS 20, grad-clip 1.0)
```

**Per-epoch model selection is NOT the headline metric.** Selection scores a
fixed balanced 1,600-utterance dev subset **full-utterance**; the headline dev
EER is the full dev split. Both are *dev*, i.e. attacks A01–A06 that training
also saw — so **neither predicts eval**. D5.11 measured this directly:
held-out-attack subsets predicted the direction of the eval change **43–49% of
the time, worse than a coin flip.** Only `evaluate.py` on A07–A19 counts.

**Why augmentation order is fixed and not arbitrary.** The chain models a
physical signal path: a room acts on the voice, then a channel colours it, then
the network drops packets, then noise adds at the receiver. Reordering would
model a physically impossible path (e.g. reverberating the packet loss).

**Every lever is opt-in and defaults OFF.** `AUG_REVERB_PROB`,
`AUG_SPEC_MASK_PROB`, `LCNN_USE_OC_SOFTMAX` all default to off/0.0, so a bare
`--train` reproduces the proven baseline rather than silently drifting.

**None of these knobs enter `feature_fingerprint()`** (D5.4) — they change the
training distribution, not the feature contract, so tuning them never
invalidates a checkpoint and never raises a spurious mismatch alarm.

---

## 6. Frontend flow (`frontend/`)

```
page.tsx  ──uses──►  useDetectSynthStream.ts (hook)
  start():
   ├─ GET /config first — sample_rate is READ, never assumed (D6.5), because
   │    fusion raises the wire rate and a hardcoded 8000 would send the 16 kHz
   │    member half the audio it was trained on, silently
   ├─ getUserMedia({mono, EC/NS/AGC on})
   ├─ AudioContext → MediaStreamSource → AnalyserNode (waveform viz)
   ├─ ScriptProcessorNode(4096)                    🔧 deprecated; AudioWorklet is modern
   ├─ WebSocket(NEXT_PUBLIC_WS_URL)                 build-time inlined (D8.1 defect 7)
   └─ onaudioprocess:
        accumulate hw-rate samples → linear-resample to config rate
        → client silence gate (rms<0.002) → float32→int16 → ws.send(buffer)
        → also retained into sessionPeaks / recorded frames so the finished
          call can be played back and seeked in the console
  onmessage: parse JSON verdict → push TimelineEvent → update UI
```

**The console renders ONE source at a time.** `source: "live" | "file" | "idle"`
is rendered, never inferred: a live stream wins while connected, otherwise the
most recent file analysis drives every tile, the gauge and the timeline. Before
D7.21 all of those read `latestResponse`, which only the WebSocket ever set — so
a correct upload verdict sat surrounded by `THREAT SCORE 0.0000`, a dead gauge
and "No Speech Detected Yet". The view model also owns `provisional`,
`strongFraction`, `pendingTier` and the escalation counters, because reading
them off the live response regardless of focus let a file view inherit a stale
countdown from a call that had already ended (D8.6).

**Two things the UI must never do**, both learned by doing them:
- **Never re-decide a verdict client-side.** `verdict = isSpeech ? server : "GENUINE"`
  overrode the server on every silent chunk; two sessions ended on silence and
  displayed GENUINE while the server had held EMERGENCY for 12 chunks (D7.12).
- **Never render "not measured yet" as 0.00.** A meter reading zero asserts
  "no threat". Below the evidence minimum the gauge shows the *provisional*
  score, dimmed and labelled, with the chunk count and what is still required
  (D7.16 / D7.19 / D8.7).

**Grad-CAM** renders as the model's true **32×15 grid** of discrete cells, not
an upscaled image — an earlier version bilinear-stretched 480 values across
~3.8 M pixels and used a rainbow colormap for a magnitude scale, implying a
precision the model does not have (D7.20).

**Call history** (`CallHistoryPanel`) reads `GET /api/v1/calls` and, on expand,
`/calls/{id}` — drawing the stored per-chunk scores as a trajectory with the
evidence regions marked. That view is what justifies storing them: a mean says
the verdict, the trajectory says *when the call turned* (D8.5).

File path: `page.tsx` `fetch(\`${API_BASE_URL}/api/v1/analyze\`)` from
`NEXT_PUBLIC_API_URL`. Both `NEXT_PUBLIC_*` vars are inlined at **build** time,
so they are Vercel project settings / Docker build args — never runtime env.
See `.env.example` and `frontend/.env.local.example`.

---

## 7. AI-change ledger

> What AI touched, when, and why. Keeps provenance explicit so you always know
> which lines are yours vs generated. "Session" = current working session.

### Session — 2026-08-22/23 · Phase 3: console history, path parity, deploy

| File | Change | Decision |
|---|---|---|
| `backend/storage.py` | **New.** `CallHistory` — SQLite audit trail. 3 tables, cascading FKs, 2 indexes. Commits once at call end, never per chunk (500 ms budget). Every method degrades rather than raising. | D8.4 |
| `backend/main.py` | `GET /api/v1/calls` + `/calls/{id}`; `record_call` on both paths | D8.4 |
| `frontend/app/page.tsx` | **`CallHistoryPanel`** — reads the audit trail, draws the stored per-chunk scores as a trajectory with evidence marked. An audit trail nobody can open is indistinguishable from none. | D8.5 |
| `backend/main.py` | **Fix:** `shown_tier` was assigned only inside the ladder, *below* the evidence-minimum early return — so calls that never met the minimum sent `INSUFFICIENT_EVIDENCE` on every chunk and then **stored `GENUINE`**. Rank lookup made tolerant of the off-ladder value. | D8.6 |
| `backend/main.py` | **Fix:** five-key `call_evidence` asymmetry between the paths (`provisional_score`, `peak_score`, `strong_chunks`, `strong_fraction` live-only; `longest_threat_run` file-only). Every value already existed on both — just not serialised. | D8.6 |
| `scripts/behaviour_baseline.py` | **Fix:** compared each path only against its own history, never upload-vs-stream in the same run. Now reports cross-path parity, measured against divergences the baseline already accepted (one diverges *by design* — hysteresis vs whole-call view). | D8.6 |
| `tests/test_path_parity.py` | +5 assertions. Two fail against the pre-fix source with the exact diagnosis. Also made the preset-dependent test SKIP rather than FAIL when `backend/presets/` is absent — it is excluded from the public repo, and the suite is documented as dataset-free. | D8.6 |
| `frontend/app/page.tsx` | **Fix:** the capture row is mic-diagnostics wording, and on a file it inverted the meaning — a correctly-cleared human read *"very weak signal"* when `strong 0%` is exactly what genuine speech looks like. Colour was inverted too (`peak ≥ 0.7 → green`, so a *more* incriminating file looked *safer*). | D8.7 |
| `frontend/app/page.tsx` | Upload dropzone collapses once a result exists — 200 px of dead space was pushing the verdict below the fold | D8.7 |
| `frontend/next.config.ts` | `devIndicators: false` (dev overlay sat in every screenshot); `output: "standalone"` made conditional on `DOCKER_BUILD` — it broke Vercel's build pipeline | D8.7, D8.9 |
| `backend/Dockerfile` | **Fix:** `COPY` the fusion checkpoints + sidecars into the image (compose supplied them via a bind mount that does not exist off a dev machine — on a real host this served **randomly initialised weights while reporting healthy**). Pre-cache Silero VAD at build time (runtime download outlived the host's port-scan timeout and killed the deploy). `MPLCONFIGDIR`, *not* `HOME` — redirecting `HOME` broke `import numpy`. | D8.9 |
| `.gitignore` | Un-ignore the two production checkpoints (3.2 MB — a clone could not start without them); exclude `demo_recordings/`, `backend/presets/`, `results/*.npz`, the corrupt PPTX | D8.8 |
| `.github/workflows/deploy.yml` | Node 18 → 20; Next 16 requires ≥20.9 and the frontend job would have failed on the first push | D8.8 |
| `README.md` | 4 screenshots; live demo links; deployment section; test count 151 → 156 | D8.8, D8.9 |
| `docs/ROADMAP.md` | **New.** Parks reverb / GSM / bootstrap-CI / Grad-CAM aggregation with invariants, rollback, and an explicit *not doing* table | — |
| **Deployed** | Console → Vercel, API → Render (Docker, free CPU). Verified from outside: `de374af350df`, `EMERGENCY 0.780473` vs local `0.780472` (CPU float rounding, not drift). | D8.9 |

**The through-line of this session's four production defects:** every one passed
17/17 suites and a clean local `docker compose up`. Three were about what the
*image contains* versus what the *host provides*; one was about what the *stored
record* says versus what the *wire* said. None was reachable by a test in this
repo. Local success proves the code, not the artifact.

---

### Earlier session
| File | Change | Phase | Decision |
|---|---|---|---|
| `requirements.txt` | Pinned full stack; `numpy==1.26.4`; added `python-multipart`, `python-dotenv`; fixed Python-version note | 0 | D0.1–D0.3, D0.6 |
| `DECISION.md` | Created (decision log); added D1.1, D1.2 | 0,1 | D0.7, D1.1, D1.2 |
| `FLOW.md` | Created (this file); §3/§4 skew-resolved, §4/§6 config-SSOT + ledger | 0,1 | D0.7, D1.1, D1.2 |
| `backend/audio.py` | Created — SSOT canonical chain (`preprocess_chunk` + `augment_chunk`) | 1A | D1.1 |
| `backend/config.py` | Added `APPLY_BANDPASS`; verdict/VAD/CORS/precision fields + `from_env()` | 1A,1B | D1.1, D1.2 |
| `backend/main.py` | Live+file paths use `preprocess_chunk`; verdict/VAD/threat/CORS/precision read config; `from_env()` in lifespan+`__main__` | 1A,1B | D1.1, D1.2 |
| `backend/train.py` | Augmentor → augment-only; `__getitem__` ends on `preprocess_chunk`; dead code removed | 1A | D1.1 |
| `backend/train.py` | **Phase 3 rework:** eval-split quarantine (raises); `WeightedRandomSampler` for imbalance; deep-clone best snapshot + save-on-improve; per-epoch full resume checkpoint (`--resume`); INT8 export **deleted** → `save_resume_checkpoint`; `--seed`/`--limit`; honest docstrings | 3 | D3.1 |
| `weights/detect_synth_int8.pth` | **Deleted** — old arch + INT8 dropped (Grad-CAM needs FP32 autograd) | 3 | D2.1, D3.1 |
| `tests/test_train_pipeline.py` | Created — Phase 3 exit test (7/7): EER prior-independence + floor/ceiling, sampler balance, eval quarantine, `--limit` class balance, resume round-trip, INT8-gone | 3 | D3.1 |
| `backend/train.py` | **D3.4 eval fix:** added `evaluate_full_utterance` + `_utterance_windows` + `balanced_dev_subset`; per-epoch model selection & headline now score PER-UTTERANCE (MEAN over all 500ms windows), not one random crop. `--dev-select-per-class` knob. Random crop kept for TRAIN augmentation only | 3 | D3.4 |
| `diagnose_eval.py` | Created — read-only D3.4 diagnostic: re-scored the trained model 3 ways (random crop / full-utt MEAN / MAX). Proved random-crop eval inflated dev EER 26.7%→17.0% | 3 | D3.4 |
| `backend/train.py` | **D4.1 refactor:** extracted `score_utterances()` as THE single full-utterance MEAN scorer; `evaluate_full_utterance()` is now a thin wrapper over it. Dev headline + eval share one code path (behavior-preserving; 10/10 train tests still pass) | 4 | D4.1 |
| `evaluate.py` | Created — sole sanctioned reader of the eval split; scores unseen attacks A07–A19 via `score_utterances`, reports pooled + per-attack EER, sleep-safe score cache. Never trains/selects/writes weights | 4 | D4.1 |
| `benchmark_latency.py` | Created — P50/P90/P99 per-chunk CPU latency on the real `process_chunk_sync` path; Grad-CAM timed separately. Measured P99 14.0 ms → ~36× real-time | 4 | D4.1 |
| `tests/test_evaluate.py` | Created — Phase 4 exit test (5/5): eval protocol parse+align, eval stays quarantined in Dataset, dev/eval share `score_utterances`, per-attack grouping, window partition | 4 | D4.1 |
| `backend/config.py` | **D3.5:** `MAX_EPOCHS` 100→20 — kill the double-trap default (barely-moving cosine LR + ~18h on CPU); bare `--train` now reproduces the validated run | 3 | D3.5 |
| `tests/test_train_pipeline.py` | **D3.5:** +3 regression tests locking the D3.4 eval fix (full-utterance windowing tiles whole signal, MEAN is interior average, selection subset balanced+seed-deterministic). 7/7 → **10/10**. Closes the un-tested-eval-glue gap that caused retrains #30–32 | 3 | D3.5 |
| `frontend/…page.tsx`, hook | WS/API URLs from `NEXT_PUBLIC_*` env with local fallback | 1B | D1.2 |
| `.env.example`, `frontend/.env.local.example` | Created — documented override surface | 1B | D1.2 |
| `tests/test_preprocessing_skew.py`, `tests/test_config_ssot.py` | Created — Phase 1A/1B exit tests (4/4, 6/6) | 1A,1B | D1.1, D1.2 |
| `backend/model.py` | **Replaced** EfficientNet-B0+TCN with LFCC-LCNN (`MaxFeatureMap` + `DetectSynthNet`); Grad-CAM retargeted to last spatial MFM; dead TCN/EfficientNet classes removed | 2 | D2.1 |
| `backend/config.py` | §3 rewritten: removed `CNN_OUTPUT_CHANNELS`/`TCN_*`/`CLASSIFIER_HIDDEN`; added `LCNN_CH1/2/3`, `LCNN_FC_DIM` | 2 | D2.1 |
| `tests/test_model_lcnn.py` | Created — Phase 2 exit test (7/7): shape/range, MFM halving + element-wise max, Grad-CAM target is 2D + gate, batch independence, lean params | 2 | D2.1 |
| `.venv/` | Deleted (broken numpy 2.0.2 env; `venv/` is now canonical) | 0 | D0.4 |
| `backend/config.py` | **D5.1:** added `FEATURE_NORM_MEAN` / `FEATURE_NORM_STD` / `APPLY_FEATURE_NORM` with measured provenance | 5 | D5.1 |
| `backend/features.py` | **D5.1:** per-channel normalization after fusion; fixed non-persistent buffers from Config. Fixes the 22.5× Log-Mel/LFCC scale imbalance that left the *more informative* channel at 4% of layer-1 signal | 5 | D5.1 |
| `scripts/compute_feature_stats.py` | Created — regenerates the D5.1 constants from the **train** split only (refuses dev/eval; builds its engine with normalization off so it can't measure a no-op) | 5 | D5.1 |
| `tests/test_feature_norm.py` | Created — Phase 5 exit test (6/6): channel balance, fixed-not-per-utterance, exact affine, off-switch, shape/finiteness, constant sanity. Suite 36 → **42** | 5 | D5.1 |
| `PROGRESS.md` | Created — full 0→100 project brief: signal path, every measured number with provenance, ranked defect list, interview preparation | 5 | D5.1 |
| `logs/train_d51.log` | **New discipline:** training now logs to a file. Earlier runs streamed to a terminal and were lost — d42's dev EER is permanently unrecoverable because of it | 5 | D5.1 |
| `README.md` | **Rewritten** (honesty pass). Removed fabricated EfficientNet+TCN / ~1.8M params / INT8-75% / EER≤5% / ≤44ms claims; replaced with measured numbers, per-attack breakdown, and an explicit "Known limitations" section | 5 | D5.2 |
| `docs/MODEL_CARD.md` | **Rewritten** v2.0.0. v1.0.0 contained an entirely **invented** per-system detection table (VALL-E, XTTS, Bark, RVC, So-VITS-SVC, OpenVoice, Fish Audio) — none of those systems appear in ASVspoof 2019 and no evaluation had been run. Correction notice retained at the top | 5 | D5.2 |
| `docs/BENCHMARKS.md` | **Rewritten** v2.0.0. The fabricated 13-stage latency budget and EER/AUC/F1 table are deleted; replaced with measured latency percentiles, per-attack EER, the d41→d42 delta, the streaming cost, and an explicit "Not measured" section | 5 | D5.2 |
| `docs/DEPLOYMENT_AND_SETUP.md` | Correction banner + **safety fix**: it instructed users to load `weights/detect_synth_int8.pth`, a **deleted file** — following the guide produced a server on random weights. Now points at a real checkpoint with `MODEL_PRECISION=fp32` | 5 | D5.2 |
| `docs/{ARCHITECTURE,PRD,API_SPEC,TESTING_STRATEGY,CHANGELOG}.md` | Correction banners naming what is stale and where the accurate source is | 5 | D5.2 |
| `verify_engine.py` | Created — first verifier of the REAL serving path (`process_chunk_sync` + real `ServerState` + Silero VAD). Reports chunk vs utterance EER and the streaming cost between them; **auto-detects checkpoint/feature-config mismatch** when class medians collapse within 0.02 | 5 | D5.3 |
| `calibrate_thresholds.py` | Created — freezes a per-chunk score pass, replays through the **real** `classify_verdict()` under candidate thresholds. Per-tier false-alarm budgets + ladder-monotonicity enforcement. Fulfils the Phase-4 commitment that thresholds are outputs of evaluation | 5 | D5.3 |
| `backend/config.py` | **D5.4:** `feature_fingerprint()` + `feature_config_summary()` — a 12-char hash over ONLY the fields that change the feature distribution. Operational fields (thresholds, limits) deliberately excluded so ops tuning never raises a false alarm | 5 | D5.4 |
| `backend/train.py` | **D5.4:** writes `<checkpoint>.meta.json` beside every saved model (fingerprint, feature config, selection EER, seed, epochs, params) | 5 | D5.4 |
| `backend/main.py` | **D5.4:** `_check_feature_compatibility()` compares the sidecar at load; loud ERROR on mismatch; status attached to the model; **`/health` degrades to `"degraded"`** and exposes the `checkpoint` block so monitoring catches what logs alone would not | 5 | D5.4 |
| `tests/test_checkpoint_compat.py` | Created — D5.4 exit test (7/7): fingerprint changes with feature config, is STABLE for operational changes, norm constants matter only when norm is on, missing sidecar = unknown (not mismatch), both verify/mismatch paths. Suite 42 → **49** | 5 | D5.4 |
| `weights/*.meta.json` | Backfilled sidecars for pre-D5.1 checkpoints with the legacy fingerprint `8be693ccab31`, upgrading them from "cannot verify" to a precise mismatch report | 5 | D5.4 |
| `backend/model.py` | **D5.5:** `conditional_gradcam` still returns `None` on failure (inference must never crash over a heatmap) but now logs with `exc_info=True`; added a module logger. The bare `except` had already hidden a real `NameError` that made Grad-CAM look like "no threat detected" on every frame | 5 | D5.5 |
| `frontend/public/` | **D5.5:** created with `.gitkeep` — `frontend/Dockerfile` does `COPY --from=builder /app/public ./public`, which failed the image build outright without it | 5 | D5.5 |
| `backend/generate_presets.py` | **D5.6: rewritten.** Was synthesising sine tones labelled "human"/"AI" and asserting a fabricated score (~0.12; measured 0.68). Now extracts REAL ASVspoof utterances through the shared telephony chain, chunk-wise so the distribution matches serving | 5 | D5.6 |
| `backend/presets/*.wav` | **D5.6:** regenerated from real speech. Bonafide from dev; **three** spoof clips from the EVAL split (unseen attacks) spanning the measured difficulty range — A09 easy (2.11%), A13 default (16.85%), A10 hard (39.21%) — so the demo shows the honest failure mode, not a cherry-picked win | 5 | D5.6 |
| `backend/presets/presets_manifest.json` | Created — utterance IDs, attacks, selection rationale, and per-attack EER **read from `results/eval_results_d42.json`** so preset labels can't drift from measurements | 5 | D5.6 |
| `frontend/…/useDetectSynthStream.ts` | **D5.7:** conditional anti-aliasing low-pass (2 Butterworth biquads @ 3800 Hz) inserted before decimation, engaged **only** when `audioCtx.sampleRate !== 8000`. Naive linear decimation aliases 6 kHz → 2 kHz at RMS 0.707 vs 0.004. Filtering unconditionally would attenuate the 3.5–4 kHz band that carries the MOST class information (top Log-Mel rows 59–63) | 5 | D5.7 |
| `backend/config.py`, `backend/main.py` | **D5.8:** `CLIENT_SILENCE_GATE_RMS` added (env-overridable) and published on `GET /config`. It was hardcoded in the frontend — a decision threshold the server could neither see nor change, the D1.2 defect reintroduced across a process boundary. Deliberately excluded from the D5.4 feature fingerprint (ops knob, not a feature parameter) | 5 | D5.8 |
| `frontend/…/useDetectSynthStream.ts` | **D5.8:** fetches the gate from `/config` at `start()`; the hardcoded value survives only as a fallback if the request fails — capture must not break because a config call did | 5 | D5.8 |
| `evaluate.py` | **D5.9:** calls `_check_feature_compatibility()` and **refuses (exit 1)** on mismatch. It has its own load path, so it bypassed the D5.4 guard entirely — and it is the script that produces the headline number. Refusing is correct here (a wrong published number beats no number) where the server only warns (live traffic must stay up) | 5 | D5.9 |
| `tests/test_client_capture.py` | Created — D5.7/D5.8 exit test (7/7): int16 round-trip, frame-size contract, gate is server-owned + env-overridable + excluded from the feature fingerprint, gate passes speech, aliasing reproduced AND the low-pass guard suppresses it, cutoff preserves the 3.5–4 kHz band. Suite 49 → **56** | 5 | D5.7, D5.8 |
| `backend/main.py` | **D5.9:** `load_model` now inspects `load_state_dict`'s `IncompatibleKeys`. Missing tensors (which silently stay randomly initialised under `strict=False`) log an ERROR and force `verified: False` / `reason: missing_parameters`, so a partially-loaded model can never report healthy. Extra keys still tolerated | 5 | D5.9 |
| `backend/model.py` | **D6.1:** optional length-agnostic head — concatenated adaptive AVG+MAX pooling, so one weight set serves any window length. Default OFF (bit-identical to the flatten head; d42/d51 still load strict) | 6 | D6.1 |
| `backend/config.py` | **D6.1:** `MODEL_WINDOW_MS` (distinct from `CHUNK_DURATION_MS`) + `LCNN_USE_ADAPTIVE_POOL`; `FEATURE_TIME_FRAMES` now derived so window/hop/frames can't drift. **D6.2:** `--wideband` sets 16 kHz + 128 mel. **D6.4:** `AUG_REVERB_PROB` | 6 | D6.1–D6.4 |
| `backend/audio.py` | **D6.1:** `preprocess_window()` — chunk-wise, so the live rolling buffer and training agree byte-for-byte; **REPEAT-pads** short input (zero-padding was a label shortcut: 78.9% of bonafide vs 70.4% of spoof are shorter than a 4 s window). **D6.4:** `_apply_room_reverb()` — randomised RT60/DRR, ordered first (source → room → device → line) | 6 | D6.1, D6.4 |
| `backend/main.py` | **D6.1:** rolling context buffer in `SessionState` — verdict still every 500 ms, scored over the last `MODEL_WINDOW_MS`; repeat-pads a partial buffer to match training | 6 | D6.1 |
| `backend/train.py` | **D6.1/D6.2:** `--window-ms`, `--adaptive-pool`, `--wideband`; crops the model window and ends on `preprocess_window` | 6 | D6.1, D6.2 |
| `evaluate.py`, `verify_engine.py` | **D6.3:** build Config from the checkpoint's `.meta.json` instead of assuming defaults. `evaluate.py` had crashed on d62 (`size mismatch [128,3584] vs [128,1024]`) — loudly, which was correct, but the sidecar already held the fix | 6 | D6.3 |
| `tests/test_reverb.py` | Created — D6.4 exit test (7/7). Counts the probabilistic branch by **instrumenting the function**, not diffing outputs: diffing reported 60/60 at p=0.5 because divergent RNG streams make everything differ. Suite 56 → **63** | 6 | D6.4 |
| `compare_evals.py` | Created — per-attack comparison of two eval runs **with a bootstrap noise floor**. Per-attack EER rests on ~4,914 spoof vs 7,355 bonafide: enough to inform, not enough to make every delta meaningful. Reports 95% CIs and marks whether intervals overlap, so a 1.5-pt move is not mistaken for an effect. Caveat recorded in its output: the bootstrap resamples utterances only, so it cannot speak to training variance across seeds | 5 | D5.9 |
| `backend/features.py` | **D7.1:** added `spec_augment()` — per-sample frequency/time masking filled with the per-channel mean. Train-only, applied after extraction *and* normalization | 7 | D7.1 |
| `backend/config.py` | **D7.1/D7.3:** `AUG_SPEC_*` masking knobs; `LCNN_USE_OC_SOFTMAX` + `OC_MARGIN_*`/`OC_ALPHA`. All excluded from `feature_fingerprint()` — they change the training distribution, not the feature contract | 7 | D7.1, D7.3 |
| `backend/losses.py` | **Created — D7.3:** `OCSoftmaxLoss`. Written as `softplus` rather than `log(1+exp(·))`: at α=20 the argument routinely reaches ±20, where the naive form overflows to `inf` and kills the run mid-epoch | 7 | D7.3 |
| `backend/model.py` | **D7.3:** `OCAngularLayer` (learnable centre, cos θ). Head split into embedding + output stages **in the same module order**, so `state_dict` keys/shapes are unchanged and d41/d42/d51/d62 still load with `strict=True` — asserted against the real d42 file on disk | 7 | D7.3 |
| `backend/train.py` | **D7.1/D7.3:** `--spec-mask-prob`, `--spec-freq/time-mask-max`, `--oc-softmax`, `--no-feature-norm`; `_forward_for_loss()` keeps the loss input and the EER score from being conflated. **D7.2:** `--dry-run` no longer inherits the default `--output` | 7 | D7.1, D7.2, D7.3 |
| `weights/detect_synth.pth` | **D7.2:** restored and repointed to **d42** (24.90% eval). It had been byte-identical to **d41** (31.36%) — the best model existed on disk and was never being served | 7 | D7.2 |
| `tests/test_spec_augment.py` | Created — D7.1 exit test (10/10). Suite 63 → 73 | 7 | D7.1 |
| `tests/test_oc_softmax.py` | Created — D7.3 exit test (12/12). Suite 73 → 85 | 7 | D7.3 |
| `backend/train.py` | **D7.4:** extracted `write_feature_sidecar()` and call it on **every** best-checkpoint save. Weights were already crash-safe; their feature contract was not, and `evaluate.py` falls back to `Config()` defaults on a missing sidecar rather than refusing — silently wrong features for any `--no-feature-norm`/`--wideband` run | 7 | D7.4 |
| `tests/test_checkpoint_compat.py` | **D7.4:** +2 tests (sidecar records the *actual* contract; sidecar survives an interrupted run). Suite 85 → **87** | 7 | D7.4 |
| `README.md`, `docs/BENCHMARKS.md`, `PROGRESS.md` | **Retraction pass.** All three explained the 24.90% EER with "51.2% of Fisher energy lies above 4 kHz". `d62` tested that hypothesis directly (16 kHz + 128 mels + 2.4× params) and **falsified it**: dev 1.92%, eval 24.90% → 29.93%. The measurement is real; the causal inference was wrong. Corrected in place with the superseded version left visible | 7 | D7.1 |

### Entire cycle (cumulative)
- Phase 0: dependency manifest corrected; project docs (DECISION/FLOW) started.
- Phase 1A: train/serve preprocessing skew eliminated by construction — one
  shared `backend/audio.py`; proven by a skew exit test.
- Phase 1B: config SSOT — reported == applied; `Config.from_env()`; fp32/CORS
  honesty fixes; env-driven frontend URLs; proven by a config exit test.
- Phase 2: architecture swapped to LFCC-LCNN (Max-Feature-Map) — 2D stays 2D,
  242K params, CPU-appropriate, recognized ASVspoof baseline; drop-in for all
  callers (Sigmoid output, Grad-CAM target preserved); proven by a model exit
  test (7/7).
- Phase 3: `train.py` made honest + robust — eval quarantined, imbalance fixed
  by a class-balanced sampler (metric left alone: EER is prior-independent),
  best-snapshot deep-cloned + saved on improve, per-epoch resume checkpoints,
  obsolete INT8 export removed, `--seed`/`--limit`, truthful docstrings. CPU
  throughput measured (~93 samples/s → ~11 min/epoch full split) → train
  full-scale locally. Proven by a training exit test (7/7) + live dry-run /
  real-FLAC smoke (dev EER 46.7%→26.7%) / resume runs. The convergence run and
  real weights are a compute step (next); the headline eval EER is Phase 4.
- Phase 4: the real convergence run landed and the honest **eval** number was
  measured on unseen attacks A07–A19 (`d41`: dev 16.72% / eval 31.36%). This is
  where "a dev number is not a result" stopped being a slogan.
- Phase 5: honesty pass across docs (fabricated per-system tables removed,
  latency restated to include VAD: ~26 ms / ~19×, not 14 ms / 36×); feature
  normalization (D5.1); the D5.4 fingerprint sidecar + `/health` degradation;
  CI upgraded from running **zero** tests to the full suite on a 3.9+3.10 matrix.
- Phase 6: `d62` at 16 kHz — best dev EER ever recorded here (**1.92%**) and
  **worse** eval EER (29.93%). The most informative failure of the project;
  it falsified the bandwidth hypothesis and redirected everything after it.
- Phase 7: **stop adding capability, deny the shortcut.** SpecAugment masking
  (D7.1) and the one-class objective (D7.3), neither of which adds a parameter;
  the dry-run/serving-checkpoint fix (D7.2); and a retraction pass over the
  falsified bandwidth claim. Runs `d71`/`d72` pending.
- *(subsequent phases appended here as they land)*

### Not yet touched (planned)
- **`d71` / `d72` eval on A07–A19** — the only numbers that decide whether
  Phase 7's thesis holds. Prediction recorded in advance (PROGRESS.md §0):
  dev EER should be *worse* than d51/d62 while eval beats d42's 24.90%.
- **`d73`** — room-reverb run for the demo channel (D6.4); code + 7 tests done.
- **Threshold calibration applied.** Computed and sitting in
  `results/threshold_calibration_d42.json` (EMERGENCY 0.995 / SYNTHETIC 0.880 /
  SUSPICIOUS 0.880 → real-caller false alarms 40.8% → 12.4%), but **not yet
  written into `Config`** — deliberately, until the shipping model is known.
- **Serving fingerprint mismatch** — `d42` is `8be693ccab31`, config default is
  `f356506c5625`, so `/health` degrades. The D5.4 guard working as designed;
  resolved in Phase 3 alongside the model choice.
- **No automated parity test for the browser capture transform** (D5.7/D5.8) —
  everything upstream of the WebSocket was measured by hand.
- Docs (`README`, `docs/*`) — Phase 5 honesty pass (remove EfficientNet/TCN,
  INT8, and any unbacked headline numbers).
