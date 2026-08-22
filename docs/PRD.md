# Detect-Synth — Product Requirement Document (PRD)

> ## ⚠️ Contains unmet targets stated as specifications
>
> The performance figures here (EER ≤5%, ≤44 ms total, <2M parameters, <8 MB INT8)
> are **product targets that were never met and in some cases never measured**.
> Measured reality: **eval EER 24.90%** on unseen attacks, **P99 14.0 ms**
> (better than the target), **242,177 parameters**, and INT8 was removed.
>
> Treat this file as historical product intent. Measured performance lives in
> [`BENCHMARKS.md`](BENCHMARKS.md) and [`../PROGRESS.md`](../PROGRESS.md).


> **Document Version:** 1.0.0
> **Classification:** Internal — Engineering & Product
> **Last Updated:** 2026-07-21
> **Owner:** Detect-Synth Core Engineering

---

## 1. Executive Summary

**Detect-Synth** is a Layer-0 real-time streaming firewall engineered to intercept, analyze, and classify synthetic voice attacks (deepfakes) targeting enterprise telephony infrastructure. It operates inline on live voice biometric authentication pipelines — banking IVRs, customer support verification portals, and identity assurance gateways — where a single undetected synthetic utterance can authorize fraudulent fund transfers, account takeovers, or identity theft.

The system processes continuous 500ms audio chunks arriving over telephony-grade channels (8kHz, G.711 μ-law encoded) and returns a binary classification verdict (`GENUINE` / `SYNTHETIC`) within a strict **≤50ms end-to-end latency budget**, making it the fastest inline deepfake firewall designed for production telephony.

---

## 2. Problem Statement

### 2.1 The Deepfake Threat Vector

Generative Text-to-Speech (TTS) models (VALL-E, XTTS, Bark) and Voice Conversion (VC) frameworks (RVC, So-VITS-SVC) have reached a fidelity threshold where cloned voices can bypass commercial voice biometric engines (Nuance Gatekeeper, Pindrop, ID R&D) with success rates exceeding 30% in controlled evaluations.

Attack surface includes:
- **Replay attacks** using pre-recorded deepfake audio injected via line-in
- **Real-time voice conversion** using live VC pipelines during active calls
- **Synthetic TTS injection** through compromised VoIP softphones

### 2.2 The Telephony Gap

The critical failure mode of existing academic deepfake detectors:

| Condition | Academic Detectors | Detect-Synth |
|---|---|---|
| Training Audio | Pristine 16kHz / 48kHz | Telephony-degraded 8kHz G.711 |
| High-Frequency Cues (>4kHz) | Relied upon heavily | Explicitly unavailable; not used |
| Codec Artifacts | Not modeled | G.711 μ-law / AMR simulation in training augmentation |
| Packet Loss / Jitter | Not modeled | Stochastic frame dropout augmentation |
| Production EER | >15% on telephony audio | Target <5% on telephony audio |

Standard detectors trained on pristine wideband audio experience catastrophic accuracy degradation (up to 40% EER increase) when evaluated on narrowband telephony signals because the discriminative high-frequency vocoder artifacts they depend on are physically absent after codec compression.

### 2.3 The Latency Constraint

Transformer-based detectors (Wav2Vec 2.0, HuBERT) introduce >200ms inference latency due to global self-attention computations across the full sequence. For a real-time inline firewall operating on live calls, this is unacceptable:

- **Call setup latency budget:** Typical IVR voice biometric verification windows are 2-5 seconds
- **Per-chunk decision requirement:** Each 500ms chunk must be classified independently within 50ms
- **Blocking risk:** Any inference delay >100ms causes perceptible call quality degradation and WebSocket backpressure

---

## 3. Business Goals & Value Proposition

| Goal | Description |
|---|---|
| **Fraud Prevention** | Block synthetic voice attacks before they reach the voice biometric engine |
| **Zero Integration Friction** | Drop-in WebSocket microservice — no modification to existing IVR infrastructure |
| **Regulatory Compliance** | Provide auditable Grad-CAM explainability for every synthetic detection event |
| **Cost Efficiency** | INT8 quantized inference enables deployment on CPU-only containers, eliminating GPU cost for inference |
| **Real-Time Operation** | ≤50ms latency enables inline operation without degrading call quality |

---

## 4. Non-Negotiable KPIs & Engineering Benchmarks

### 4.1 Latency Budgets

| Pipeline Stage | Latency Allocation | Constraint |
|---|---|---|
| WebSocket Frame Receive | ≤2ms | Kernel-level network buffer |
| Zero-Copy Tensor Conversion | ≤1ms | `np.frombuffer` + `torch.from_numpy` (no copy) |
| Silero VAD Inference | ≤5ms | ONNX Runtime optimized graph |
| RMS Normalization | ≤1ms | Vectorized NumPy operation |
| Dual-Domain Feature Extraction | ≤8ms | `torchaudio` fused transforms |
| CNN-TCN Hybrid Inference | ≤25ms | INT8 quantized forward pass |
| Decision Routing + Smoothing | ≤2ms | Scalar comparison + deque average |
| Grad-CAM Generation (conditional) | ≤15ms | **Only triggered when score ≥ 0.75** |
| WebSocket Response Dispatch | ≤2ms | Pre-serialized JSON template |
| **Total (without Grad-CAM)** | **≤44ms** | **Within 50ms budget** |
| **Total (with Grad-CAM)** | **≤59ms** | Grad-CAM adds ~15ms only on threats |

### 4.2 Classification Performance Targets

| Metric | Target | Evaluation Condition |
|---|---|---|
| Equal Error Rate (EER) | ≤5.0% | 8kHz G.711 μ-law telephony simulation |
| False Acceptance Rate (FAR) | ≤2.0% | Synthetic audio misclassified as genuine |
| False Rejection Rate (FRR) | ≤8.0% | Genuine audio misclassified as synthetic |
| Area Under ROC Curve (AUC) | ≥0.97 | Full threshold sweep |

### 4.3 Resource Constraints

| Resource | Specification |
|---|---|
| Audio Chunk Window | 500ms → 4000 samples at fs = 8000Hz |
| Model Parameter Count | <2M parameters (EfficientNet-B0 + TCN) |
| INT8 Quantized Model Size | <8MB on disk |
| Peak RAM (inference) | <512MB including model + buffers |
| Concurrent WebSocket Connections | ≥50 simultaneous streams per instance |

---

## 5. Target Users & Personas

| Persona | Role | Interaction |
|---|---|---|
| **Security Operations Engineer** | Monitors real-time dashboard for synthetic alerts | Views confidence scores, Grad-CAM heatmaps, and threat timeline |
| **IVR Platform Integrator** | Connects Detect-Synth as inline middleware | Uses WebSocket API to pipe audio chunks and receive verdicts |
| **ML/AI Engineer** | Retrains or fine-tunes the model on new deepfake datasets | Uses training pipeline with telephony augmentation |
| **Compliance Officer** | Audits detection decisions for regulatory reporting | Reviews Grad-CAM explainability artifacts per flagged call |

---

## 6. User Stories & Acceptance Criteria

### US-01: Real-Time Voice Authentication Shielding
> **As a** Security Operations Engineer,
> **I want** every incoming voice biometric authentication attempt to be screened for synthetic audio in real-time,
> **So that** no deepfake voice can bypass our IVR identity verification.

**Acceptance Criteria:**
- [ ] System processes 500ms audio chunks continuously without frame drops
- [ ] Classification verdict returned within ≤50ms per chunk
- [ ] Dashboard displays SECURE (green) or CRITICAL ALERT (red) status in real-time

### US-02: Explainable Detection Decisions
> **As a** Compliance Officer,
> **I want** every synthetic detection to include a visual explanation of which audio regions triggered the alert,
> **So that** I can audit and justify detection decisions to regulators.

**Acceptance Criteria:**
- [ ] Grad-CAM heatmap generated for every frame with score ≥ 0.75
- [ ] Heatmap overlay rendered on spectrogram in the dashboard
- [ ] Zero Grad-CAM compute overhead on genuine (clean) audio frames

### US-03: Drop-In Telephony Integration
> **As an** IVR Platform Integrator,
> **I want** a single WebSocket endpoint that accepts raw PCM audio and returns JSON verdicts,
> **So that** I can integrate Detect-Synth without modifying my existing telephony stack.

**Acceptance Criteria:**
- [ ] Single endpoint: `ws://<host>/ws/v1/firewall`
- [ ] Input: Raw binary PCM frames (int16, mono, 8kHz)
- [ ] Output: JSON with `verdict`, `confidence`, `timestamp`, and optional `gradcam_base64`

### US-04: Hardware-Agnostic Deployment
> **As a** DevOps Engineer,
> **I want** the system to automatically detect and use the best available compute device,
> **So that** I can deploy the same container image on CUDA GPUs, Apple Silicon Macs, or CPU-only VMs.

**Acceptance Criteria:**
- [ ] Dynamic device resolution: CUDA → MPS → CPU fallback chain
- [ ] Zero hardcoded `.cuda()` calls anywhere in the codebase
- [ ] Single Docker image deployable across all hardware targets

---

## 7. Risk Matrix

| Risk | Severity | Likelihood | Mitigation |
|---|---|---|---|
| Novel TTS architecture evades detector | High | Medium | Continuous retraining pipeline with new deepfake datasets |
| WebSocket backpressure under load | High | Low | Async thread pool isolation + connection-level rate limiting |
| INT8 quantization accuracy loss | Medium | Medium | Post-quantization validation against FP32 baseline |
| Codec mismatch (non-G.711 input) | Medium | Medium | Frontend resampling + backend normalization guard |
| Adversarial audio perturbations | High | Low | RMS normalization + feature-level robustness from dual-domain fusion |

---

## 8. Out of Scope (v1.0)

- Speaker identification / diarization
- Multi-language speech recognition
- Audio transcription or ASR integration
- Historical call recording batch analysis (future v2.0 feature)
- Mobile SDK for on-device inference

---

## 9. Success Criteria for Production Release

- [ ] All KPIs in Section 4 met on telephony-degraded evaluation set
- [ ] ≤50ms p99 latency under 50 concurrent WebSocket connections
- [ ] Zero-copy memory pipeline verified with zero redundant allocations
- [ ] Grad-CAM conditional execution verified (score ≥ 0.75 threshold)
- [ ] Hardware-agnostic device resolution tested on CUDA, MPS, and CPU
- [ ] Full API documentation and security audit completed
- [ ] Dashboard renders real-time verdicts with <100ms visual update latency
