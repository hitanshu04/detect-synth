# DECISION LOG — DetectSynth

> **Purpose.** Every meaningful engineering decision made while changing this
> codebase is recorded here, with the *reasoning* — why this approach, why this
> library, why this trade-off. This is the "director's commentary" for the
> project. If an interviewer asks "why did you do X?", the answer is here.
>
> **Format.** Newest phase on top. Each decision is an ADR (Architecture
> Decision Record): **Context → Decision → Why → Alternatives rejected →
> Consequences.** Decisions are immutable once accepted; if we reverse one, we
> add a new entry that supersedes it (we never silently edit history).
>
> **Legend:** ✅ accepted · 🔄 proposed (awaiting your approval) · ⏪ superseded

---

## Session meta

- **Detector strategy:** Path C ("scoped-but-real"), A-ready — train genuinely
  on ASVspoof 2019 LA, report the *real* EER, keep the architecture identical to
  the full-rigor version so cross-dataset eval can bolt on later.
- **Architecture target:** LFCC-LCNN (recognized anti-spoofing baseline),
  replacing the current EfficientNet→TCN. See Phase 2.
- **Compute reality:** Local machine is an **Intel (x86_64) Mac** — MPS is
  physically unavailable (see D0.5). Training runs on CPU locally, or a free
  cloud GPU; decided at Phase 3.
- **Honesty policy:** No headline number appears in docs unless a real measured
  artifact backs it. Fabricated metrics get deleted or relabeled as targets.
- **Working rule:** one phase at a time; each phase has an exit test; the user
  is quizzed on the changes before accepting a phase.

---

## Phase 1 — Canonical preprocessing + config SSOT

### D1.1 ✅ Collapse three preprocessing chains into one shared `preprocess_chunk`
- **Context.** The model was trained by `train.py`, served live by
  `process_chunk_sync`, and served on uploads by `analyze_audio_file_sync` —
  and each of the three hand-rolled a *different* audio transform chain:
  - **Train:** µ-law + packet-dropout + noise + **gain jitter**, no pre-emphasis.
  - **Live:** **bandpass** → µ-law → rms, VAD gate, no pre-emphasis.
  - **File:** µ-law → rms → pre-emphasis, no bandpass, no VAD.
  So three distinct input distributions fed one model.
- **Decision.** Create `backend/audio.py` as the single source of truth with a
  clean two-way split, and wire all three call sites to it:
  - `preprocess_chunk()` — **deterministic**, shared by train + live + file.
    Fixed order: `[bandpass?] → µ-law → rms_normalize → pre_emphasis →
    fit_length → clamp`.
  - `augment_chunk()` — **stochastic**, TRAIN-ONLY (packet dropout + noise),
    applied *before* `preprocess_chunk`.
  Contract: `train = …→augment→preprocess→features`,
  `serve = …→preprocess→features`. Both end on the identical
  `preprocess→features` tail.
- **Why (first principles).** A classifier learns a decision boundary over the
  *exact* distribution of numbers it was trained on. If inference preprocessing
  differs by even a constant, the boundary doesn't transfer — this is
  **train/serve skew**, and it silently destroys accuracy while every unit test
  still "passes." One shared deterministic function makes skew *structurally
  impossible*: there is only one chain, so train and serve cannot diverge.
- **Sub-decisions (each its own first-principles call):**
  - **Bandpass DEFAULT-OFF (`Config.APPLY_BANDPASS=False`).** At 8 kHz, Nyquist
    is already 4 kHz, so the downsample band-limits for us. A hard 300–3400 Hz
    telephony bandpass would additionally discard 3400–4000 Hz — precisely the
    high-frequency band where vocoder/synthesis artifacts concentrate. Cutting
    it throws away the detector's evidence. Kept as a measurable knob for
    Phase 4, off by default.
  - **Gain jitter REMOVED from augmentation.** The deterministic chain
    rms-normalizes every chunk, which erases absolute scale. Any upstream gain
    multiply is therefore mathematically nullified downstream — it was dead,
    misleading code. Deleted rather than kept-as-decoration.
  - **µ-law in `preprocess_chunk`, not `augment_chunk`.** µ-law is a
    deterministic codec round-trip, part of the channel every path must model
    identically. Leaving it in augmentation would (a) skip it at serve time and
    (b) double-encode if train also called preprocess. It belongs in the shared
    deterministic tail.
  - **Per-chunk granularity in the file path.** Live only ever sees one 500 ms
    chunk, so its rms is computed per-chunk. The file path therefore **chunks
    first, then preprocesses each chunk** — normalizing the whole file then
    slicing would rms over a different window and reintroduce skew.
  - **VAD stays a serve-side GATE, outside the shared chain.** VAD decides
    *whether* to score a chunk; it does not transform the audio the model sees.
    It also must run on RAW audio *before* rms-normalization (which would
    amplify an ambient floor up to target and fool the gate). So it lives in
    `process_chunk_sync`, not in `preprocess_chunk`.
- **Alternatives rejected.** *Pick one existing chain and copy it to the other
  two* → fragile (next edit re-diverges) and still embeds the bandpass/gain
  mistakes. *A hard ITU-T bandpass everywhere* → discards detector evidence
  (see above). *Whole-file normalize then chunk* → window-mismatch skew.
- **Consequences.** Skew is eliminated by construction and **proven** by
  `tests/test_preprocessing_skew.py`: on one fixed waveform, the train / live /
  file tails yield byte-identical waveforms *and* identical `[2,64,32]` feature
  tensors (4/4 asserts pass). New knob `Config.APPLY_BANDPASS` documented.
  Follow-ups deferred to **Phase 1B**: the live VAD threshold is still hardcoded
  `0.35` (ignores `Config.VAD_THRESHOLD=0.70`), and `classify_verdict` still
  hardcodes thresholds — reported-vs-applied config SSOT is the next fix.

---

## Phase 0 — Environment & ground truth

### D0.1 ✅ Pin `numpy==1.26.4` (hard `< 2.0` constraint)
- **Context.** `import torch` crashed in `.venv` with *"A module compiled using
  NumPy 1.x cannot be run in NumPy 2.0.2 … Failed to initialize NumPy:
  _ARRAY_API not found."* Torch 2.2.2 was fine; numpy was 2.0.2.
- **Decision.** Pin numpy to exactly 1.26.4.
- **Why (first principles).** PyTorch 2.2.2's compiled C-extensions were built
  against NumPy's **1.x C-ABI** (the binary layout of `PyArrayObject`, the
  `_ARRAY_API` symbol table). NumPy 2.0 changed that ABI. So this is **not** a
  Python-level version mismatch you can shrug off — it's a *binary* mismatch:
  the `.so` files literally look for symbols that no longer exist. The only
  fixes are (a) rebuild torch against numpy 2.x, or (b) hold numpy < 2. Since we
  don't build torch from source, (b) is correct.
- **Alternatives rejected.** *Upgrade torch to a numpy-2-compatible build* →
  would churn the whole stack and risk MPS/behaviour changes for zero benefit.
  *Leave it unpinned (`numpy>=1.24`)* → this is exactly the bug; a fresh
  `pip install` resolves to 2.x and breaks.
- **Consequences.** Reproducible imports. Anyone installing from
  `requirements.txt` gets a working stack. Revisit only if we deliberately
  upgrade torch.

### D0.2 ✅ Pin the *entire* ML stack exactly (`==`), not `>=`
- **Context.** Original `requirements.txt` used floors (`torch>=2.0.0`,
  `numpy>=1.24.0`, …). Two machines installing months apart get different
  resolved versions.
- **Decision.** Pin `torch==2.2.2`, `torchaudio==2.2.2`, `torchvision==0.17.2`,
  and every other dep, to the versions of the known-good `venv/`.
- **Why.** ML reproducibility is binary-level, not API-level. torch/torchaudio/
  torchvision are an **ABI-coupled triple** — they must move together or C++
  ops fail to load. Exact pins turn "works on my machine" into "works on the
  machine the manifest describes." Floors are how D0.1's bug entered.
- **Alternatives rejected.** *Compatible-release (`~=`)* → still lets numpy
  float to 2.x within a minor line; not tight enough for an ABI-sensitive stack.
- **Consequences.** Upgrades become deliberate, reviewed events (re-run the
  smoke test after any bump). Slightly more manual dependency maintenance —
  acceptable for a portfolio project that must *always* run in a demo.

### D0.3 ✅ Add missing runtime dep `python-multipart==0.0.20`
- **Context.** `main.py:871` `analyze_file(file: UploadFile = File(...))`.
  FastAPI parses `multipart/form-data` uploads via the `python-multipart`
  package. It was installed in `venv/` but **absent from requirements.txt**.
- **Decision.** Add it to the manifest (also `python-dotenv`, needed from Phase
  1 for env-overridable config).
- **Why.** This is a **lazy-failure landmine**: the server boots fine and only
  throws *"Form data requires python-multipart to be installed"* the first time
  someone uploads a file — i.e. live, in the demo, not at build. A clean Docker
  image built from the old manifest would ship broken. Declaring real runtime
  deps explicitly is correctness, not hygiene.
- **Consequences.** `/api/v1/analyze` works in a clean build. requirements.txt
  now reflects *actual* runtime needs.

### D0.4 ✅ Delete broken `.venv/`, standardize on `venv/`
- **Context.** Two virtualenvs: `venv/` (numpy 1.26.4, works) and `.venv/`
  (numpy 2.0.2, crashes). Both are 3.9.6; identical except numpy.
- **Decision.** `rm -rf .venv`; use `venv/` as the single canonical environment.
- **Why.** Tooling auto-discovers `.venv` *by name first*, so IDEs silently
  select the **broken** env — the likely reason the crash kept recurring. A
  venv holds no source code and is regenerable from requirements.txt, so
  deletion is safe and loses nothing.
- **Alternatives rejected.** *Repair `.venv` in place* (downgrade its numpy) →
  can't reach PyPI from this sandbox to do it offline, and keeping two envs
  preserves the footgun. *Keep both* → the auto-select trap remains.
- **Consequences.** One canonical env. Verified post-delete: `venv/bin/python`
  imports `torch 2.2.2 | numpy 1.26.4` with zero ABI warnings. Pre-delete
  inspection confirmed `.venv` held only `bin/include/lib/share/pyvenv.cfg`
  (no source). Done 2026-08-11, on user confirmation.

### D0.5 ✅ Record hardware finding: Intel Mac, no MPS (informational)
- **Context.** Compute plan assumed "Local Mac (MPS)." Probing showed:
  `hw.optional.arm64` unset, no `/opt/homebrew`, interpreter `x86_64`,
  `torch.backends.mps.is_available() == False` while `is_built() == True`.
- **Decision.** Treat this as a genuine Intel Mac; MPS is unavailable. Defer the
  "CPU-local vs free cloud GPU" choice to Phase 3.
- **Why.** MPS is the Apple-Silicon-only Metal backend; torch ships MPS in the
  build but it can only *activate* on arm64 hardware. No code change needed —
  `resolve_device()` already falls back CUDA→MPS→CPU correctly, so it selects
  CPU here, which is right.
- **Consequences.** Phase 3 training is CPU-bound locally (slower). Our scoped
  LCNN-on-cached-features plan is feasible on CPU; a cloud GPU remains an option
  for the training step only.

### D0.6 ✅ Keep local Python 3.9.6; keep Docker target at 3.10
- **Context.** requirements.txt header said "≥3.10"; both venvs are 3.9.6; the
  Dockerfile builds on `python:3.10-slim`.
- **Decision.** Validate locally on 3.9.6, keep the container on 3.10; the code
  uses no 3.10-only syntax.
- **Why.** No reason to force a local Python upgrade (none is installed, and
  installing one is out-of-scope churn). The container gives us the clean 3.10
  reproducibility check for free in CI. Manifest header updated to say exactly
  this so it stops implying 3.9 is unsupported.
- **Consequences.** A minor local/container version gap, explicitly documented;
  the from-scratch install is verified in Docker/CI (Phase 6/7), not just
  locally.

### D0.7 ✅ Adopt DECISION.md, FLOW.md, and pre-acceptance quizzes
- **Context.** User requested a permanent decision log, an execution-flow map,
  and a comprehension gate before accepting major changes.
- **Decision.** Maintain this file + `FLOW.md`; before asking the user to accept
  any phase, quiz them and only proceed on a pass.
- **Why.** The goal isn't just working code — it's the user *owning the mental
  model* well enough to defend every choice in a senior interview. Writing the
  "why" down and testing recall is how that ownership gets built and verified.
- **Consequences.** Slightly slower cadence; much stronger interview readiness
  and a self-documenting repo.
