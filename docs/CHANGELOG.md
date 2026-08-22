# Detect-Synth — Changelog

> ## ⚠️ Stops before the work that matters
>
> This changelog ends at the initial scaffold and describes an
> "EfficientNet-TCN hybrid" that no longer exists. Everything since — the
> architecture replacement, real training, honest evaluation, and the feature
> normalization fix — is recorded as ADRs in
> [`../DECISION.md`](../DECISION.md) and summarised in
> [`../PROGRESS.md`](../PROGRESS.md) §7.


> All notable changes to this project will be documented in this file.
> Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
> Versioning adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Added
- Phase 1: Complete documentation suite
  - `docs/PRD.md` — Product Requirement Document with KPIs, user stories, and acceptance criteria
  - `docs/ARCHITECTURE.md` — System architecture with zero-copy pipeline, dual-domain fusion, and CNN-TCN hybrid design
  - `docs/API_SPEC.md` — WebSocket API specification with binary frame protocol and JSON response schemas
  - `docs/DEPLOYMENT_AND_SETUP.md` — Deployment guide covering local, Docker, and cloud (AWS/GCP/Azure) setups
  - `docs/BENCHMARKS.md` — Performance benchmarks with latency budgets and quantization impact analysis
  - `docs/MODEL_CARD.md` — ML model card with training details, evaluation results, and ethical considerations
  - `docs/SECURITY.md` — Security architecture with threat model, attack vectors, and defense mechanisms
  - `docs/TESTING_STRATEGY.md` — Testing strategy with unit/integration/performance test specifications
  - `docs/CONTRIBUTING.md` — Contributing guidelines with branch strategy, code standards, and PR process
  - `docs/CHANGELOG.md` — This changelog
  - `README.md` — Repository root README with project overview and quick-start guide

### Engineering Guidelines Enforced
- Dynamic hardware-agnostic device resolution (CUDA → MPS → CPU fallback)
- Conditional Grad-CAM execution (backward pass only when score ≥ 0.75)
- Zero hardcoded `.cuda()` calls across entire codebase

---

## [1.0.0] — TBD

### Planned (Phase 2–4)
- Core ML feature extraction engine (`backend/features.py`)
- EfficientNet-TCN hybrid neural architecture (`backend/model.py`)
- Training pipeline with telephony augmentation (`backend/train.py`)
- FastAPI WebSocket backend with async inference (`backend/main.py`)
- Configuration management (`backend/config.py`)
- Next.js real-time security dashboard (`frontend/`)
