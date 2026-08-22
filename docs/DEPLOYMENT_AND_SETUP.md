# Detect-Synth — Deployment & Setup Guide

> **Document Version:** 1.0.0 — ⚠️ **PARTIALLY OUT OF DATE**
> **Last Updated:** 2026-07-21 · correction banner added 2026-08-14

> ## ⚠️ Read before following this guide
>
> This document predates the current architecture. Known-wrong instructions:
>
> | This guide says | Reality |
> |---|---|
> | Load `weights/detect_synth_int8.pth` | **That file was deleted.** Following this yields a server running on random weights. Use `weights/detect_synth.d42.pth`. |
> | `MODEL_PRECISION=int8` | INT8 was removed — it saved ~1% and Grad-CAM needs autograd. **Serving is FP32.** |
> | `model.py` = "EfficientNet-TCN" | It is an **LFCC-LCNN**, 242,177 parameters. |
> | "~1.8M param model" | **242,177 parameters**, 985 KB FP32. |
> | Thresholds `0.98 / 0.92` | Applied values are `0.85 / 0.70 / 0.55`. See `backend/config.py` — it is the single source of truth. |
> | "trains in 15–30 minutes" | ~4 hours for 20 epochs on 8 CPU cores. |
>
> Also unfixed: `frontend/Dockerfile` copies a `public/` directory that does not
> exist, so the frontend image will fail to build.
>
> **Authoritative sources:** [`../PROGRESS.md`](../PROGRESS.md),
> [`../DECISION.md`](../DECISION.md), [`../README.md`](../README.md).

---

## 1. System Requirements

### 1.1 Minimum Hardware

| Component | Development | Production |
|---|---|---|
| **CPU** | 4 cores (Intel/AMD/Apple Silicon) | 8+ cores (x86_64 or ARM64) |
| **RAM** | 8 GB | 16 GB minimum |
| **Storage** | 2 GB free | 10 GB free (logs + model weights) |
| **GPU (optional)** | Apple Silicon MPS or NVIDIA GTX 1060+ | NVIDIA T4 / A10G / L4 (CUDA 11.8+) |

### 1.2 Software Dependencies

| Software | Minimum Version | Purpose |
|---|---|---|
| Python | 3.10+ | Runtime |
| Node.js | 18 LTS+ | Frontend build and dev server |
| npm | 9+ | Package management |
| Git | 2.30+ | Version control |
| Docker (optional) | 24+ | Containerized deployment |
| NVIDIA Driver (optional) | 525+ | CUDA GPU support |

---

## 2. Repository Structure

```
DetectSynth/
├── DETECT-SYNTH.docx          # Master SSOT document
├── README.md                   # Repository overview
├── docs/                       # Documentation suite
│   ├── PRD.md                  # Product Requirement Document
│   ├── ARCHITECTURE.md         # System Architecture
│   ├── API_SPEC.md             # WebSocket API Specification
│   ├── DEPLOYMENT_AND_SETUP.md # This document
│   ├── BENCHMARKS.md           # Performance Benchmarks
│   ├── MODEL_CARD.md           # ML Model Card
│   ├── SECURITY.md             # Security Architecture
│   ├── TESTING_STRATEGY.md     # Testing Strategy
│   ├── CONTRIBUTING.md         # Contributing Guidelines
│   └── CHANGELOG.md            # Version changelog
├── backend/                    # Python FastAPI backend
│   ├── __init__.py
│   ├── config.py               # Hyperparameters & constants
│   ├── features.py             # Dual-domain feature fusion engine
│   ├── model.py                # LFCC-LCNN (Max-Feature-Map) architecture
│   ├── train.py                # Training loop with telephony augmentation
│   └── main.py                 # FastAPI WebSocket server
├── frontend/                   # Next.js frontend application
│   ├── package.json
│   ├── pages/
│   │   └── index.js            # Main page with MediaRecorder integration
│   └── components/
│       └── SecurityDashboard.jsx  # Real-time security dashboard
├── weights/                    # Model checkpoints (git-ignored)
│   └── .gitkeep
├── requirements.txt            # Python dependencies
├── Dockerfile                  # Production container image
├── docker-compose.yml          # Multi-service orchestration
├── .env.example                # Environment variable template
└── .gitignore                  # Git exclusion rules
```

---

## 3. Local Development Setup

### 3.1 Clone & Navigate

```bash
git clone <repository-url>
cd DetectSynth
```

### 3.2 Backend Setup (Python)

```bash
# Create isolated virtual environment
python3 -m venv .venv
source .venv/bin/activate  # macOS/Linux
# .venv\Scripts\activate   # Windows

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# Verify hardware detection
python -c "
import torch
device = torch.device(
    'cuda' if torch.cuda.is_available()
    else 'mps' if torch.backends.mps.is_available()
    else 'cpu'
)
print(f'Compute device: {device}')
print(f'PyTorch version: {torch.__version__}')
"
```

### 3.3 Backend Dependencies (`requirements.txt`)

```
# Core ML Framework
torch>=2.1.0
torchaudio>=2.1.0

# ONNX Runtime for Silero VAD
onnxruntime>=1.16.0

# Web Framework
fastapi>=0.104.0
uvicorn[standard]>=0.24.0
websockets>=12.0

# Signal Processing
numpy>=1.24.0
scipy>=1.11.0

# Image Processing (Grad-CAM heatmaps)
matplotlib>=3.8.0
Pillow>=10.0.0

# Utilities
python-dotenv>=1.0.0
pydantic>=2.5.0
```

### 3.4 Start Backend Server

```bash
# Development mode with hot reload
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload

# Production mode (single worker, WebSocket-compatible)
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --workers 1 --log-level info
```

> **⚠️ Important:** WebSocket connections are stateful. Use `--workers 1` in production or deploy behind a WebSocket-aware load balancer (e.g., NGINX with `proxy_pass` and `Upgrade` headers).

### 3.5 Frontend Setup (Next.js)

```bash
cd frontend

# Install Node.js dependencies
npm install

# Start development server
npm run dev
# Frontend accessible at http://localhost:3000
```

### 3.6 Environment Variables

Copy the template and configure:

```bash
cp .env.example .env
```

**`.env.example` contents:**

```env
# ─── Server Configuration ───
HOST=0.0.0.0
PORT=8000
LOG_LEVEL=info

# ─── Model Configuration ───
# CORRECTED 2026-08-14: detect_synth_int8.pth was DELETED (INT8 removed —
# it saved ~1%, and Grad-CAM requires a backward pass). Serving is FP32.
MODEL_CHECKPOINT_PATH=./weights/detect_synth.d42.pth
MODEL_PRECISION=fp32
SAMPLE_RATE=8000
CHUNK_DURATION_MS=500

# ─── Threshold Configuration ───
EMERGENCY_THRESHOLD=0.98
SYNTHETIC_THRESHOLD=0.70
GRADCAM_THRESHOLD=0.75

# ─── Connection Limits ───
MAX_CONNECTIONS=50
MAX_FRAME_RATE=4
IDLE_TIMEOUT_SEC=300
MAX_SESSION_SEC=3600

# ─── Frontend Configuration ───
NEXT_PUBLIC_WS_URL=ws://localhost:8000/ws/v1/firewall
NEXT_PUBLIC_API_URL=http://localhost:8000
```

---

## 4. Docker Deployment

### 4.1 Dockerfile

```dockerfile
# ─── Stage 1: Python Backend ───
FROM python:3.11-slim AS backend

WORKDIR /app

# Install system dependencies for audio processing
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ ./backend/
COPY weights/ ./weights/

EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
```

### 4.2 Docker Compose

```yaml
version: "3.9"

services:
  backend:
    build:
      context: .
      dockerfile: Dockerfile
    ports:
      - "8000:8000"
    environment:
      - MODEL_CHECKPOINT_PATH=./weights/detect_synth.d42.pth
      - MODEL_PRECISION=fp32
      - LOG_LEVEL=info
      - MAX_CONNECTIONS=50
    volumes:
      - ./weights:/app/weights:ro
    restart: unless-stopped
    deploy:
      resources:
        limits:
          memory: 1G
          cpus: "4"

  frontend:
    build:
      context: ./frontend
      dockerfile: Dockerfile
    ports:
      - "3000:3000"
    environment:
      - NEXT_PUBLIC_WS_URL=ws://backend:8000/ws/v1/firewall
    depends_on:
      backend:
        condition: service_healthy
    restart: unless-stopped
```

### 4.3 Build & Run

```bash
# Build images
docker compose build

# Start services
docker compose up -d

# View logs
docker compose logs -f backend

# Stop services
docker compose down
```

### 4.4 NVIDIA GPU Support (Docker)

```bash
# Requires NVIDIA Container Toolkit installed
docker compose up -d --gpus all

# Or specify in docker-compose.yml:
# deploy:
#   resources:
#     reservations:
#       devices:
#         - driver: nvidia
#           count: 1
#           capabilities: [gpu]
```

---

## 5. Free Deployment (Students & Research)

Detect-Synth's INT8 quantized model runs entirely on CPU within the ≤50ms latency budget. **No GPU is required for inference.** This enables 100% free hosting:

| Component | Free Platform | Why This One |
|---|---|---|
| **Frontend (Next.js)** | [Vercel](https://vercel.com) (free forever) | Built by the Next.js team — zero-config GitHub deploy |
| **Backend (FastAPI + WS)** | [Render.com](https://render.com) (free tier) | Supports WebSockets, Docker, persistent connections |
| **Model Training** | [Google Colab](https://colab.research.google.com) (free T4 GPU) | 242K param model; ~4 h for 20 epochs on 8 CPU cores |
| **Model Weights** | [Hugging Face Hub](https://huggingface.co) (free) | Upload `.pth`, download in backend at startup |

**Total cost: ₹0**

### 5.1 Deploy Frontend to Vercel

```bash
# From the frontend/ directory
npm install -g vercel
vercel --prod
# Set environment variable: NEXT_PUBLIC_WS_URL=wss://your-render-url.onrender.com/ws/v1/firewall
```

### 5.2 Deploy Backend to Render.com

1. Push your repo to GitHub
2. Create a new **Web Service** on Render.com
3. Set build command: `pip install -r requirements.txt`
4. Set start command: `uvicorn backend.main:app --host 0.0.0.0 --port $PORT --workers 1`
5. Set environment variable: `MODEL_CHECKPOINT_PATH=./weights/detect_synth.d42.pth`

> **Note:** Render free tier spins down after 15 minutes of inactivity. First request after spin-down takes ~30 seconds to cold-start. For always-on, upgrade to the paid tier ($7/month).

### 5.3 Train on Google Colab

```python
# In a Colab notebook cell:
!git clone <your-repo-url>
%cd DetectSynth

# Install dependencies
!pip install -r requirements.txt

# Dry-run test
!python -m backend.train --dry-run

# Full training (upload ASVspoof 2019 LA to Google Drive first)
# from google.colab import drive
# drive.mount('/content/drive')
# !python -m backend.train --train --data-dir /content/drive/MyDrive/ASVspoof2019_LA
```

---

## 6. Enterprise Cloud Deployment

### 5.1 AWS (ECS / EKS)

| Component | AWS Service | Configuration |
|---|---|---|
| Container orchestration | ECS Fargate or EKS | Single-task WebSocket service |
| Load balancer | ALB with WebSocket support | Sticky sessions enabled |
| GPU inference | EC2 G4dn (T4) or G5 (A10G) | Optional — CPU inference viable |
| Container registry | ECR | Private image repository |
| Secrets | Secrets Manager | Model paths, API keys |

### 5.2 GCP (Cloud Run / GKE)

| Component | GCP Service | Configuration |
|---|---|---|
| Serverless containers | Cloud Run (WebSocket support) | Min instances = 1 for warm start |
| Kubernetes | GKE with GPU node pools | T4 GPU nodes |
| Container registry | Artifact Registry | Private image repository |

### 5.3 Azure (ACI / AKS)

| Component | Azure Service | Configuration |
|---|---|---|
| Container instances | ACI | Single-container deployment |
| Kubernetes | AKS with GPU nodes | NC-series VMs |
| Container registry | ACR | Private image repository |

---

## 6. Production Checklist

### 6.1 Pre-Deployment

- [ ] Model checkpoint file exists at `MODEL_CHECKPOINT_PATH`
- [ ] INT8 quantization verified against FP32 baseline (EER within 0.5%)
- [ ] Environment variables configured (no defaults in production)
- [ ] Health endpoint returns `200 OK` with `model_loaded: true`
- [ ] WebSocket connection test passes with sample audio

### 6.2 Security

- [ ] TLS/SSL termination configured (use `wss://` in production)
- [ ] CORS origins restricted to known dashboard domains
- [ ] Rate limiting configured per connection
- [ ] No debug mode in production (`LOG_LEVEL=info` or `warning`)

### 6.3 Monitoring

- [ ] Application logs streaming to centralized log aggregator
- [ ] Health check endpoint registered with load balancer
- [ ] Latency metrics tracked (p50, p95, p99)
- [ ] Alert configured for latency > 50ms (p99)
- [ ] Alert configured for error rate > 1%

### 6.4 Scaling

- [ ] WebSocket-aware load balancer configured (sticky sessions)
- [ ] Horizontal scaling policy defined (connections per instance)
- [ ] Vertical scaling limits set (memory, CPU)
- [ ] Graceful shutdown handling verified (drain existing connections)

---

## 7. Troubleshooting

### 7.1 Common Issues

| Issue | Cause | Resolution |
|---|---|---|
| `Model checkpoint not found` | Missing weights file | Download or train model; verify `MODEL_CHECKPOINT_PATH` |
| `CUDA out of memory` | GPU VRAM exhausted | Reduce `MAX_CONNECTIONS` or switch to INT8 quantization |
| `MPS not available` | macOS < 12.3 or non-Apple Silicon | Update macOS or fallback to CPU |
| `WebSocket connection refused` | Backend not running or port blocked | Verify `uvicorn` is running; check firewall rules |
| `High latency (>50ms)` | CPU under load or unquantized model | Enable INT8 quantization; check CPU utilization |
| `Frame drops / backpressure` | Slow inference blocking event loop | Verify `asyncio.to_thread` isolation is active |

### 7.2 Debug Mode

```bash
# Verbose logging
LOG_LEVEL=debug uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload

# Profile inference latency
python -c "
from backend.model import DetectSynthNet
from backend.config import Config
import torch, time

config = Config()
model = DetectSynthNet(config)
model.eval()

x = torch.randn(1, 2, 64, 32).to(config.DEVICE)
# Warmup
for _ in range(10): model(x)
# Benchmark
times = []
for _ in range(100):
    t = time.perf_counter()
    with torch.no_grad(): model(x)
    times.append((time.perf_counter() - t) * 1000)
print(f'Inference: {sum(times)/len(times):.1f}ms avg, {sorted(times)[94]:.1f}ms p95')
"
```
