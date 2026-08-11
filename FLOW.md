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
  └─ __main__ block (main.py:1061)
       ├─ lsof/kill any zombie process on :8000        (main.py:1066)
       └─ uvicorn.run("backend.main:app", …)           (main.py:1084)
            └─ FastAPI app created (main.py:635) with lifespan=lifespan
                 └─ lifespan() startup (main.py:584)
                      ├─ Config()                        → resolve_device() → cpu/mps/cuda
                      ├─ load_model(config)              (main.py:524)
                      │     ├─ DetectSynthNet(config)
                      │     ├─ torch.load(weights/detect_synth.pth) if present, strict=False
                      │     └─ .to(device).eval()        [runs FP32 by design]
                      ├─ TelephonyFeatureFusionEngine(config).to(device).eval()
                      ├─ load_vad_model()                (main.py:491)
                      │     └─ torch.hub silero-vad, else None → energy fallback
                      └─ _server_state = ServerState(…)  [global singleton]
```

After startup, `_server_state` is a **read-only singleton** shared across all
connections. Per-connection mutable state lives in `SessionState` (main.py:135).

---

## 3. Request path A — live WebSocket (the "firewall")

**Endpoint:** `@app.websocket("/ws/v1/firewall")` → `firewall_websocket()` (main.py:918)

```
Browser mic ─(int16 PCM, 8kHz, 500ms frames)─► WS
  firewall_websocket()                         (main.py:918)
   ├─ capacity check (MAX_CONNECTIONS)
   ├─ accept(); session = SessionState()
   └─ loop:
        ├─ receive_bytes()  (idle-timeout guarded)
        ├─ max-session-duration check
        ├─ validate_frame()                     (main.py:255)  size/parity checks
        └─ await asyncio.to_thread(process_chunk_sync, …)   ← blocking ML off event loop
             └─ process_chunk_sync()            (main.py:258)
                  1. np.frombuffer → torch → /32768         (int16 → [-1,1])
                  2. fit_length() to CHUNK_SAMPLES (4000)    (deterministic grid for VAD)
                  3. VAD on RAW audio: silero (mean prob over 256-sample windows) or energy_vad_fallback()
                     └─ is_speech = speech_prob >= 0.35        🔧 hardcoded, ignores VAD_THRESHOLD (Phase 1B)
                  4. if is_speech: ✅ preprocess_chunk() — the SHARED canonical chain (backend/audio.py)
                  5. feature_engine(audio) → [2,64,32] → unsqueeze → [1,2,64,32]
                  6. model(features) → raw_score              (torch.no_grad)
                  7. score_window.append(raw_score)
                  8. if raw_score ≥ GRADCAM_THRESHOLD(0.75): conditional_gradcam()  [backward pass]
                  9. consecutive_threats bookkeeping (≥0.60)
                 10. smoothed = median(score_window)
                 11. classify_verdict(raw, smoothed, consec, config)   🔧 HARDCODES 0.85/0.70/0.55 (Phase 1B)
                 12. build JSON response dict
        └─ websocket.send_json(response)
```

**Key concurrency fact:** the event loop never blocks on PyTorch — every
`process_chunk_sync` runs in a thread via `asyncio.to_thread`, so one slow
inference can't stall other connections. (Interview-relevant: this is *the*
reason the server can claim real-time behavior under concurrency.)

---

## 4. Request path B — file upload

**Endpoint:** `@app.post("/api/v1/analyze")` → `analyze_file()` (main.py:870)

```
POST multipart file
  analyze_file()                                (main.py:870)   [needs python-multipart — D0.3]
   ├─ extension allow-list (.wav/.mp3/.flac/.ogg/.m4a)
   ├─ read bytes; size floor check
   └─ await asyncio.to_thread(analyze_audio_file_sync, …)
        └─ analyze_audio_file_sync()            (main.py:652)
             1. torchaudio.load(bytes) → mono → resample to 8kHz
             2. ✅ chunk FIRST into 500ms slices, THEN preprocess_chunk() per chunk
                (per-chunk rms = skew-parity with live; whole-file norm would differ)
             3. per chunk: feature_engine → model → raw_score → classify_verdict
             4. aggregate: median/avg/max; Grad-CAM on highest chunk
             5. return aggregated JSON
```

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
> **Phase 1B** still owed: VAD threshold hardcode (0.35 vs Config 0.70) and
> `classify_verdict` hardcoded thresholds → config SSOT.

---

## 5. The model 🔧 (Phase 2 replaces this)

**`backend/model.py` → `DetectSynthNet.forward()` (model.py:445)** — *current*
architecture (to be swapped for LFCC-LCNN):

```
features [B,2,64,32]
  └─ EfficientNet-B0 stem (Conv2d reconfigured 3→2 input channels)
  └─ efficientnet.features[:4]        → [B,40,8,4]
  └─ projection Conv2d(40→128→256)    → [B,256,8,4]
  └─ reshape [B,256,8,4] → [B,256,32]   ⚠ flattens (freq×time) into a fake "temporal" axis
  └─ TemporalConvNet (causal, dilations 1,2,4)   ⚠ "causality" is meaningless post-flatten
  └─ pool → classifier FC(128→64)→GELU→Dropout(0.3)→FC(64→1)→Sigmoid
  → score ∈ [0,1]
```

`conditional_gradcam()` (model.py:544) registers hooks on the projection layer
and runs a backward pass **only** when score ≥ threshold (cost-saving). Requires
FP32 (backward pass) — this is why serving is FP32, not INT8 (see DECISION.md,
Phase 5 will reconcile the docs).

**`backend/features.py` → `TelephonyFeatureFusionEngine.forward()` (features.py:197):**
```
waveform [4000]
  ├─ MelSpectrogram(n_mels=64, n_fft=512, hop=128) → log → [64,32]     (Branch A)
  └─ LFCC(n_lfcc=40) → interpolate → [64,32]                           (Branch B)
  → stack → [2,64,32]
```

---

## 6. Frontend flow (`frontend/`)

```
page.tsx  ──uses──►  useDetectSynthStream.ts (hook)
  start():
   ├─ getUserMedia({sampleRate:8000, mono, EC/NS/AGC on})
   ├─ AudioContext(8000) → MediaStreamSource → AnalyserNode (waveform viz)
   ├─ ScriptProcessorNode(4096)                         🔧 deprecated; AudioWorklet is modern
   ├─ WebSocket(BACKEND_WS_URL)                          🔧 hardcoded ws://localhost:8000 (Phase 1: env var)
   └─ onaudioprocess:
        accumulate hw-rate samples → linear-resample to 8kHz (4000/chunk)
        → client silence gate (rms<0.002) → float32→int16 → ws.send(buffer)
  onmessage: parse JSON verdict → push TimelineEvent → update UI
```

File path: `page.tsx` `fetch("http://localhost:8000/api/v1/analyze")` 🔧 also
hardcoded (Phase 1: env var).

---

## 7. AI-change ledger

> What AI touched, when, and why. Keeps provenance explicit so you always know
> which lines are yours vs generated. "Session" = current working session.

### This session
| File | Change | Phase | Decision |
|---|---|---|---|
| `requirements.txt` | Pinned full stack; `numpy==1.26.4`; added `python-multipart`, `python-dotenv`; fixed Python-version note | 0 | D0.1–D0.3, D0.6 |
| `DECISION.md` | Created (decision log); added D1.1 | 0,1 | D0.7, D1.1 |
| `FLOW.md` | Created (this file); updated §3/§4 skew-resolved + ledger | 0,1 | D0.7, D1.1 |
| `.venv/` | ✅ Deleted (broken numpy 2.0.2 env; `venv/` is now canonical) | 0 | D0.4 |
| `backend/audio.py` | ✅ **Created** — SSOT for audio transforms: `preprocess_chunk` (deterministic, shared) + `augment_chunk` (train-only) + primitives | 1A | D1.1 |
| `backend/config.py` | Added `APPLY_BANDPASS: bool = False` knob (bandpass default-off) | 1A | D1.1 |
| `backend/main.py` | Live + file paths rewired to shared `preprocess_chunk`; removed local rms/pre-emphasis/bandpass; file path chunks-first; dropped dead `F_audio` import | 1A | D1.1 |
| `backend/train.py` | `TelephonyAugmentor` reduced to augment-only (dropout+noise); dataset `__getitem__` ends on shared `preprocess_chunk`; deleted µ-law/gain/dropout/noise methods + dead `F_audio` import | 1A | D1.1 |
| `tests/test_preprocessing_skew.py` | ✅ **Created** — proves train==live==file at waveform + feature level (4/4 pass) | 1A | D1.1 |

### Entire cycle (cumulative)
- Phase 0: dependency manifest corrected; project docs (DECISION/FLOW) started.
- Phase 1A: train/serve preprocessing skew eliminated by construction — one
  shared `backend/audio.py`; proven by a skew exit test.
- *(subsequent phases appended here as they land)*

### Not yet touched (planned)
- `backend/main.py` — Phase 1B (config-driven thresholds: VAD 0.35 hardcode,
  `classify_verdict`; CORS), Phase 5 (precision reporting).
- `backend/config.py` — Phase 1B (env-overridable via dotenv, SSOT).
- `backend/features.py` — minor, Phase 2 (feed LCNN).
- `backend/model.py` — Phase 2 (replace with LFCC-LCNN).
- `backend/train.py` — Phase 3 (ASVspoof training, imbalance handling).
- `frontend/…` — Phase 1B (env-var URLs).
