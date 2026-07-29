# 🛡️ Detect-Synth

### Real-Time Synthetic Voice Firewall for Enterprise Telephony

> **Layer-0 streaming deepfake detection** — classifies every 500ms audio chunk in ≤50ms to protect voice biometric authentication from generative TTS/VC attacks over telephony-grade channels.

---

## The Problem

Enterprise voice authentication (Banking IVRs, Identity Verification Portals) relies on voice biometrics. These are now actively exploited by:

- **Text-to-Speech** models (VALL-E, XTTS, Bark) generating cloned voices
- **Voice Conversion** frameworks (RVC, So-VITS-SVC) transforming live speech
- **Replay attacks** using pre-recorded synthetic audio

Existing detectors fail in production because they train on pristine 16kHz audio, but real telephony operates at **8kHz** (G.711 μ-law) — stripping the high-frequency cues they depend on. Heavy transformer models also exceed the latency budget for inline operation.

## The Solution

Detect-Synth is a **purpose-built telephony deepfake firewall** that:

| Capability | Specification |
|---|---|
| **Processes** | 500ms audio chunks (4000 samples @ 8kHz) |
| **Responds in** | ≤50ms end-to-end (44ms typical, clean frames) |
| **Uses** | Dual-domain feature fusion (Log-Mel + LFCC → 2-channel tensor) |
| **Powered by** | EfficientNet-B0 CNN + Dilated Causal TCN (~1.8M params) |
| **Optimized with** | INT8 dynamic quantization (75% memory reduction) |
| **Explains with** | Conditional Grad-CAM (only on threats, score ≥ 0.75) |
| **Deploys on** | CUDA GPUs, Apple Silicon (MPS), or CPU — zero code changes |

---

## Architecture

```
[Next.js Dashboard] → [WebSocket] → [FastAPI Backend]
                                          │
                                    Zero-Copy Ingestion
                                          │
                                    Silero VAD (ONNX)
                                          │
                                    RMS Normalization
                                          │
                                   ┌──────┴──────┐
                                   │             │
                              Log-Mel (64)   LFCC (40)
                                   │             │
                                   └──────┬──────┘
                                          │
                                   Channel Fusion [2, 64, 32]
                                          │
                                   EfficientNet-B0 (CNN)
                                          │
                                   Causal TCN (Temporal)
                                          │
                                   Sigmoid → Score [0.0 – 1.0]
                                          │
                                   Dual-Threshold Router
                                          │
                              ┌────────────┴────────────┐
                              │                         │
                        Score ≥ 0.98              Score < 0.98
                     CRITICAL ALERT           3-Chunk Smoothing
                     (short-circuit)                │
                              │              Smoothed ≥ 0.70?
                              │              ├── Yes → SYNTHETIC
                              │              └── No  → GENUINE
                              │
                        Grad-CAM (if ≥ 0.75)
                              │
                     [JSON Verdict → Dashboard]
```

---

## Quick Start

### Prerequisites

- Python 3.10+
- Node.js 18+
- Git

### Backend

```bash
# Clone repository
git clone <repository-url>
cd DetectSynth

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Verify hardware detection
python -c "
import torch
device = torch.device(
    'cuda' if torch.cuda.is_available()
    else 'mps' if torch.backends.mps.is_available()
    else 'cpu'
)
print(f'Device: {device}')
"

# Start server
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

### Frontend

```bash
cd frontend
npm install
npm run dev
# Dashboard at http://localhost:3000
```

### Docker

```bash
docker compose up -d
# Backend: http://localhost:8000
# Frontend: http://localhost:3000
```

---

## API

Single WebSocket endpoint for real-time audio streaming:

```
ws://localhost:8000/ws/v1/firewall
```

**Send:** Binary PCM frames (int16, mono, 8kHz, 500ms = 8000 bytes)
**Receive:** JSON verdict

```json
{
    "classification": {
        "verdict": "GENUINE",
        "raw_score": 0.08,
        "smoothed_score": 0.11,
        "alert_level": "SECURE"
    },
    "explainability": {
        "gradcam_triggered": false,
        "gradcam_base64": null
    },
    "processing_time_ms": 32.1
}
```

Full specification: [docs/API_SPEC.md](docs/API_SPEC.md)

---

## Performance Targets

| Metric | Target |
|---|---|
| End-to-end latency (clean) | ≤44ms |
| End-to-end latency (threat + Grad-CAM) | ≤59ms |
| EER (8kHz telephony) | ≤5.0% |
| Model size (INT8) | ~8 MB |
| Peak RAM (50 connections) | <512 MB |
| Concurrent streams | ≥50 per instance |

Full benchmarks: [docs/BENCHMARKS.md](docs/BENCHMARKS.md)

---

## Documentation

| Document | Description |
|---|---|
| [PRD.md](docs/PRD.md) | Product requirements, KPIs, user stories |
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | System architecture, data pipeline, neural design |
| [API_SPEC.md](docs/API_SPEC.md) | WebSocket protocol, JSON schemas, error codes |
| [DEPLOYMENT_AND_SETUP.md](docs/DEPLOYMENT_AND_SETUP.md) | Local, Docker, and cloud deployment guides |
| [BENCHMARKS.md](docs/BENCHMARKS.md) | Latency budgets, throughput targets, benchmark scripts |
| [MODEL_CARD.md](docs/MODEL_CARD.md) | Model architecture, training details, ethical considerations |
| [SECURITY.md](docs/SECURITY.md) | Threat model, attack vectors, defense mechanisms |
| [TESTING_STRATEGY.md](docs/TESTING_STRATEGY.md) | Test pyramid, unit/integration/performance tests |
| [CONTRIBUTING.md](docs/CONTRIBUTING.md) | Branch strategy, code standards, PR process |
| [CHANGELOG.md](docs/CHANGELOG.md) | Version history and release notes |

---

## Engineering Guidelines

Three production engineering rules enforced across the entire codebase:

### 1. Hardware-Agnostic Device Resolution
```python
device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)
```
Zero hardcoded `.cuda()` calls. Deployable on NVIDIA GPUs, Apple Silicon, or CPU without code changes.

### 2. Conditional Grad-CAM Execution
```python
# Backward pass ONLY on threat frames — saves 95% of explainability compute
gradcam = generate_gradcam(model, tensor, score) if score >= 0.75 else None
```

### 3. Zero-Copy Memory Pipeline
```python
# No redundant RAM allocations — shared memory from network buffer to tensor
raw = np.frombuffer(ws_bytes, dtype=np.int16)
tensor = torch.from_numpy(raw).to(device).float() / 32768.0
```

---

## Project Structure

```
DetectSynth/
├── README.md                   # This file
├── docs/                       # Full documentation suite (10 files)
├── backend/                    # Python FastAPI backend
│   ├── config.py               # Hyperparameters & constants
│   ├── features.py             # Dual-domain feature fusion engine
│   ├── model.py                # EfficientNet-TCN architecture
│   ├── train.py                # Training with telephony augmentation
│   └── main.py                 # FastAPI WebSocket server
├── frontend/                   # Next.js dashboard
│   ├── pages/index.js          # MediaRecorder + WebSocket client
│   └── components/
│       └── SecurityDashboard.jsx  # Real-time security UI
├── weights/                    # Model checkpoints (git-ignored)
├── tests/                      # Test suite
├── requirements.txt            # Python dependencies
├── Dockerfile                  # Production container
└── docker-compose.yml          # Multi-service orchestration
```

---

## License

Proprietary — Internal use only. See LICENSE for details.
