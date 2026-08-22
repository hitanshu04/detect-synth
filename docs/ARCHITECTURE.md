# Detect-Synth — System Architecture & Data Pipeline

> ## ⚠️ Superseded in part — read this first
>
> Written before the current architecture. It describes an **EfficientNet-B0 +
> dilated causal TCN** backbone. That design was removed: the flatten from an
> `[8,4]` frequency×time grid into a 32-step "temporal" sequence is
> frequency-major, so the TCN's causality guarded an ordering that did not
> exist, and only 4 real time steps survived.
>
> The model is now an **LFCC-LCNN** (Max-Feature-Map), **242,177 parameters**.
> The feature engine also now applies per-channel normalization.
> Sections on INT8 quantization no longer apply — serving is FP32.
>
> Accurate now: [`../FLOW.md`](../FLOW.md) (execution flow),
> [`../DECISION.md`](../DECISION.md) D2.1 and D5.1 (why the architecture and the
> feature front-end changed), [`../PROGRESS.md`](../PROGRESS.md) §4.


> **Document Version:** 1.0.0
> **Classification:** Internal — Engineering
> **Last Updated:** 2026-07-21
> **Owner:** Detect-Synth Core Engineering

---

## 1. Architectural Overview

Detect-Synth is a **streaming microservice architecture** composed of four decoupled execution layers:

1. **Presentation Layer** — Next.js real-time security dashboard
2. **Transport Layer** — Full-duplex WebSocket binary channel
3. **Processing Layer** — FastAPI async ingestion, VAD filtering, feature extraction
4. **Intelligence Layer** — Quantized EfficientNet-TCN hybrid neural classifier

All layers communicate through non-blocking, zero-copy data pathways optimized for telephony-grade audio at 8kHz sampling rate.

---

## 2. High-Level System Diagram

```
┌─────────────────────────────────────────────────────────────────────┐
│                    NEXT.JS FRONTEND APPLICATION                     │
│                                                                     │
│  ┌──────────────┐  ┌───────────────┐  ┌──────────────────────────┐ │
│  │ MediaRecorder │  │  Confidence   │  │   Grad-CAM Heatmap       │ │
│  │ API (500ms)   │  │  Meter + LED  │  │   Overlay Renderer       │ │
│  └──────┬───────┘  └───────▲───────┘  └──────────▲───────────────┘ │
│         │                  │                     │                   │
└─────────┼──────────────────┼─────────────────────┼───────────────────┘
          │ Binary PCM       │ JSON Verdict        │ Base64 Heatmap
          ▼                  │                     │
┌─────────┴──────────────────┴─────────────────────┴───────────────────┐
│              WEBSOCKET TRANSPORT (ws:///ws/v1/firewall)               │
│                    Full-Duplex Binary Frames                         │
└─────────┬────────────────────────────────────────────────────────────┘
          │
          ▼
┌──────────────────────────────────────────────────────────────────────┐
│                     FASTAPI INGESTION ENGINE                         │
│                                                                      │
│  ┌─────────────────────────────────────────────────────────────────┐ │
│  │                ZERO-COPY BUFFER BRIDGE                          │ │
│  │  raw = np.frombuffer(ws_bytes, dtype=np.int16)                 │ │
│  │  tensor = torch.from_numpy(raw).to(device).float() / 32768.0  │ │
│  └──────────────────────────┬──────────────────────────────────────┘ │
│                             │                                        │
│  ┌──────────────────────────▼──────────────────────────────────────┐ │
│  │              SILERO VAD ONNX FILTER NODE                        │ │
│  │  if speech_probability < 0.5 → DROP FRAME (save compute)       │ │
│  └──────────────────────────┬──────────────────────────────────────┘ │
│                             │ Valid Speech                           │
│  ┌──────────────────────────▼──────────────────────────────────────┐ │
│  │            RMS AMPLITUDE NORMALIZER                             │ │
│  │  rms = sqrt(mean(x²));  x_norm = x / (rms + ε)                │ │
│  └──────────────────────────┬──────────────────────────────────────┘ │
│                             │                                        │
│  ┌──────────────────────────▼──────────────────────────────────────┐ │
│  │         TORCHAUDIO FEATURE FUSION ENGINE                        │ │
│  │                                                                  │ │
│  │  ┌─────────────────┐   ┌──────────────────┐                     │ │
│  │  │  Log-Mel Spec   │   │  LFCC Transform   │                    │ │
│  │  │  [1, 64, 32]    │   │  [1, 40, 32]      │                    │ │
│  │  └────────┬────────┘   └────────┬──────────┘                    │ │
│  │           │     Interpolate     │                                │ │
│  │           │     to [1,64,32]    │                                │ │
│  │           └──────────┬──────────┘                                │ │
│  │                      ▼                                           │ │
│  │            Channel Concatenation                                 │ │
│  │              [2, 64, 32]                                         │ │
│  └──────────────────────┬──────────────────────────────────────────┘ │
│                         │                                            │
│  ┌──────────────────────▼──────────────────────────────────────────┐ │
│  │        ASYNC THREAD POOL ISOLATION                              │ │
│  │  await asyncio.to_thread(model.forward, feature_tensor)        │ │
│  └──────────────────────┬──────────────────────────────────────────┘ │
│                         │                                            │
└─────────────────────────┼────────────────────────────────────────────┘
                          │
                          ▼
┌──────────────────────────────────────────────────────────────────────┐
│           QUANTIZED EFFICIENTNET-TCN HYBRID NEURAL CORE              │
│                                                                      │
│  ┌────────────────────────────┐  ┌─────────────────────────────────┐│
│  │   EfficientNet-B0 CNN      │  │  Dilated 1D Causal TCN          ││
│  │   (Spatial Vocoder         │  │  (Temporal Prosody               ││
│  │    Artifact Detection)     │  │   Evaluation)                    ││
│  │   Input: [2, 64, 32]      │  │  Input: [256, 8, 4] → flatten   ││
│  │   Output: [256, 8, 4]     │  │  Output: [128]                   ││
│  └────────────┬───────────────┘  └──────────────┬──────────────────┘│
│               └──────────────┬──────────────────┘                    │
│                              ▼                                       │
│                    Fusion → FC → Sigmoid                             │
│                    Output: scalar [0.0 → 1.0]                        │
│                    0.0 = Genuine | 1.0 = Synthetic                   │
└──────────────────────┬───────────────────────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────────────────────┐
│                DUAL-THRESHOLD DECISION ROUTER                        │
│                                                                      │
│  if score >= 0.98:                                                   │
│      → SHORT-CIRCUIT IMMEDIATE EMERGENCY ALERT                      │
│      → Skip smoothing, dispatch CRITICAL verdict instantly           │
│                                                                      │
│  else:                                                               │
│      → Append to 3-chunk Moving Average Window (deque, maxlen=3)    │
│      → smoothed_score = mean(window)                                │
│      → if smoothed_score >= 0.70: verdict = SYNTHETIC               │
│      → else: verdict = GENUINE                                      │
│                                                                      │
│  CONDITIONAL GRAD-CAM (score >= 0.75):                               │
│      → Backward pass through last conv layer                        │
│      → Generate spectrogram heatmap overlay                         │
│      → Encode as base64 PNG for dashboard                           │
└──────────────────────┬───────────────────────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────────────────────┐
│              NEXT.JS REAL-TIME SECURITY DASHBOARD                    │
│                                                                      │
│  ┌──────────┐  ┌───────────────┐  ┌────────────────────────────┐   │
│  │ Threat   │  │  Confidence   │  │  Grad-CAM Spectrogram      │   │
│  │ Timeline │  │  Score Gauge  │  │  Heatmap Overlay           │   │
│  └──────────┘  └───────────────┘  └────────────────────────────┘   │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 3. Hardware-Agnostic Device Resolution

All PyTorch operations use dynamic device selection. **Zero hardcoded `.cuda()` calls exist in the codebase.**

```python
import torch

def resolve_device() -> torch.device:
    """
    Dynamic hardware resolution with priority fallback:
    1. NVIDIA CUDA GPU (cloud/datacenter)
    2. Apple Silicon MPS (local Mac development)
    3. CPU (generic containerized environments)
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")

# Global singleton — resolved once at startup
DEVICE = resolve_device()
```

**Deployment matrix:**

| Environment | Detected Device | Use Case |
|---|---|---|
| AWS/GCP with NVIDIA GPU | `cuda` | Production inference at scale |
| Apple Silicon Mac (M1/M2/M3/M4) | `mps` | Local development & testing |
| Docker container (CPU-only) | `cpu` | CI/CD pipelines, cost-optimized deployment |

---

## 4. Zero-Copy Memory Pipeline

### 4.1 Design Philosophy

Traditional audio processing pipelines create multiple copies of the same data as it traverses from network buffer → Python object → NumPy array → PyTorch tensor. Each copy introduces:

- **Latency:** Memory allocation + memcpy operations
- **GC Pressure:** Python's garbage collector must track and free each intermediate object
- **RAM Waste:** 4000 samples × multiple copies × concurrent connections = significant overhead

Detect-Synth eliminates all redundant copies:

```
Network Buffer → np.frombuffer (view, no copy) → torch.from_numpy (shared memory) → .to(device)
```

### 4.2 Memory Layout Per Pipeline Stage

| Pipeline Stage | Data Structure | Shape | Memory | Copy? |
|---|---|---|---|---|
| Inbound WebSocket Frame | Raw binary bytes | [8000 bytes] | Kernel network buffer | — |
| Zero-Copy NumPy View | int16 array | [4000] | **Shared** with network buffer | ❌ No copy |
| Float32 Tensor | float32 tensor | [4000] | Device memory | ✅ Type conversion (necessary) |
| Log-Mel Spectrogram | 2D matrix | [1, 64, 32] | Device tensor graph | Computed |
| LFCC Feature Map | 2D matrix | [1, 40, 32] → interpolated [1, 64, 32] | Device tensor graph | Computed |
| Dual Fused Tensor | Multi-channel | [2, 64, 32] | Device tensor graph | ❌ `torch.cat` (view-compatible) |
| CNN Spatial Features | 3D grid | [256, 8, 4] | Device tensor graph | Computed |
| TCN Temporal Output | 1D vector | [128] | Device tensor graph | Computed |
| Softmax Score | Scalar | [1] | CPU shared pointer | `.item()` extraction |

---

## 5. Signal Preprocessing Pipeline

### 5.1 Silero VAD — Voice Activity Detection

**Purpose:** Filter out silence, background noise, and empty line hum before expensive feature extraction and inference.

**Implementation:**
- Runtime: ONNX Runtime (CPU-optimized, <5ms inference)
- Threshold: `speech_prob >= 0.5` → proceed; else → drop frame
- Compute savings: Up to **40% of GPU cycles** saved by filtering non-speech frames

**Decision flow:**
```
Audio Chunk (4000 samples)
    │
    ▼
Silero VAD ONNX → speech_probability
    │
    ├── prob >= 0.5 → PROCEED to normalization
    └── prob < 0.5  → DROP FRAME → Return {"verdict": "NO_SPEECH", "score": 0.0}
```

### 5.2 RMS Amplitude Normalization

**Purpose:** Standardize volume levels across heterogeneous microphone hardware, carrier compression levels, and network conditions.

**Formula:**

```
RMS = sqrt(mean(x²))
x_normalized = x / (RMS + ε)     where ε = 1e-8
```

**Why RMS over Peak Normalization:**
- Peak normalization is sensitive to single-sample spikes (click noise)
- RMS captures the perceptual energy level of the signal
- More robust to telephony line noise artifacts

---

## 6. Dual-Domain Feature Fusion Engine

### 6.1 Rationale

Single-domain feature representations (Mel-only or MFCC-only) lose critical discriminative information when operating on narrowband telephony audio. Detect-Synth fuses two complementary spectral representations:

| Feature | Domain | Captures | Shape |
|---|---|---|---|
| **Log-Mel Spectrogram** | Perceptual (log-frequency) | Auditory formant structure, harmonic patterns | [1, 64, 32] |
| **LFCC** | Linear (linear-frequency) | Phase discontinuities, vocoder artifacts, telephony codec fingerprints | [1, 40, 32] → interpolated to [1, 64, 32] |

### 6.2 Fusion Strategy

```python
# Branch A: Log-Mel Spectrogram
mel_spec = torchaudio.transforms.MelSpectrogram(
    sample_rate=8000,
    n_fft=512,
    hop_length=128,
    n_mels=64
)(waveform)
log_mel = torch.log(mel_spec + 1e-8)  # [1, 64, 32]

# Branch B: LFCC
lfcc = torchaudio.transforms.LFCC(
    sample_rate=8000,
    n_lfcc=40,
    speckwargs={"n_fft": 512, "hop_length": 128}
)(waveform)  # [1, 40, 32]

# Interpolate LFCC to match Mel dimensions
lfcc_resized = F.interpolate(
    lfcc.unsqueeze(0), size=(64, 32), mode="bilinear", align_corners=False
).squeeze(0)  # [1, 64, 32]

# Channel concatenation → 2-channel "image"
fused = torch.cat([log_mel, lfcc_resized], dim=0)  # [2, 64, 32]
```

The resulting `[2, 64, 32]` tensor is analogous to a 2-channel image where the CNN backbone learns cross-domain spatial correlations between perceptual and linear spectral representations.

---

## 7. Neural Architecture — EfficientNet-TCN Hybrid

### 7.1 Design Rationale

| Component | Role | Why Chosen |
|---|---|---|
| **EfficientNet-B0** (modified) | Spatial feature extractor | Compound-scaled CNN with <5M base params; efficient depth/width/resolution scaling |
| **Dilated 1D Causal TCN** | Temporal sequence modeler | Parallel computation (no recurrence), exponentially growing receptive field via dilation |

**Why not Transformers?**
- Self-attention is O(n²) in sequence length — too expensive for 50ms budget
- TCNs provide similar long-range dependency modeling with O(n) complexity
- Causal convolutions ensure no future frame leakage (critical for streaming)

### 7.2 Architecture Specification

```
Input: [batch, 2, 64, 32]
         │
         ▼
┌─────────────────────────────────┐
│  Modified EfficientNet-B0       │
│  - Input channels: 2 (not 3)   │
│  - Stem conv modified           │
│  - MBConv blocks preserved      │
│  - Output: [batch, 256, 8, 4]  │
└────────────┬────────────────────┘
             │
             ▼ Adaptive Pool + Flatten
        [batch, 256 * 8 * 4] = [batch, 8192]
             │
             ▼ Linear projection
        [batch, 128]
             │
             ▼
┌─────────────────────────────────┐
│  Dilated 1D Causal TCN          │
│  - 3 residual blocks            │
│  - Dilation factors: [1, 2, 4]  │
│  - Kernel size: 3               │
│  - Channels: 128                │
│  - Causal padding               │
│  - Output: [batch, 128]        │
└────────────┬────────────────────┘
             │
             ▼
┌─────────────────────────────────┐
│  Classification Head            │
│  FC(128 → 64) → ReLU → Drop    │
│  FC(64 → 1) → Sigmoid          │
│  Output: scalar [0.0 → 1.0]    │
└─────────────────────────────────┘
```

### 7.3 INT8 Dynamic Quantization

Post-training dynamic quantization reduces model size by ~75% and accelerates CPU inference:

```python
quantized_model = torch.quantization.quantize_dynamic(
    model,
    {torch.nn.Linear, torch.nn.Conv1d},
    dtype=torch.qint8
)
```

| Metric | FP32 | INT8 Quantized |
|---|---|---|
| Model Size | ~30MB | ~8MB |
| Inference Latency (CPU) | ~40ms | ~22ms |
| Accuracy (EER) | 4.2% | 4.5% (acceptable degradation) |

---

## 8. Dual-Threshold Decision Router

### 8.1 Routing Logic

The decision router implements two pathways to balance **response speed** against **false positive reduction:**

```python
from collections import deque

class DecisionRouter:
    def __init__(self):
        self.window = deque(maxlen=3)   # 3-chunk moving average
        self.EMERGENCY_THRESHOLD = 0.98 # Immediate alert
        self.SYNTHETIC_THRESHOLD = 0.70 # Smoothed verdict
        self.GRADCAM_THRESHOLD = 0.75   # Conditional explainability

    def route(self, raw_score: float) -> dict:
        # Path 1: Emergency short-circuit
        if raw_score >= self.EMERGENCY_THRESHOLD:
            self.window.clear()  # Reset — high confidence override
            return {
                "verdict": "SYNTHETIC",
                "confidence": raw_score,
                "alert_level": "CRITICAL",
                "smoothed": False,
                "trigger_gradcam": True  # Always explain emergencies
            }

        # Path 2: Moving average smoothing
        self.window.append(raw_score)
        smoothed = sum(self.window) / len(self.window)

        verdict = "SYNTHETIC" if smoothed >= self.SYNTHETIC_THRESHOLD else "GENUINE"
        trigger_gradcam = raw_score >= self.GRADCAM_THRESHOLD

        return {
            "verdict": verdict,
            "confidence": smoothed,
            "raw_score": raw_score,
            "alert_level": "WARNING" if verdict == "SYNTHETIC" else "SECURE",
            "smoothed": True,
            "trigger_gradcam": trigger_gradcam
        }
```

### 8.2 Threshold Justification

| Threshold | Value | Purpose |
|---|---|---|
| `EMERGENCY_THRESHOLD` | 0.98 | Skip smoothing — the model is overwhelmingly confident this is synthetic |
| `SYNTHETIC_THRESHOLD` | 0.70 | After smoothing, classify as synthetic (reduces single-frame false positives) |
| `GRADCAM_THRESHOLD` | 0.75 | Only compute expensive backward pass when threat is plausible |

---

## 9. Conditional Grad-CAM Explainability

### 9.1 Conditional Execution Gate

**Critical optimization:** Grad-CAM requires a backward pass through the CNN, which is expensive (~15ms). It is **only triggered when `score >= 0.75`**, ensuring zero unnecessary compute on clean audio frames.

```python
def maybe_generate_gradcam(
    model: nn.Module,
    input_tensor: torch.Tensor,
    score: float,
    threshold: float = 0.75
) -> Optional[str]:
    """
    Conditional Grad-CAM: backward pass ONLY on threat frames.
    Returns base64-encoded PNG heatmap or None.
    """
    if score < threshold:
        return None  # Zero compute overhead on clean frames

    # Enable gradient tracking for Grad-CAM
    input_tensor.requires_grad_(True)
    # ... Grad-CAM backward pass logic ...
    # ... Generate heatmap overlay on spectrogram ...
    # ... Encode as base64 PNG ...
    return base64_heatmap_string
```

### 9.2 Grad-CAM Algorithm

1. Hook into the last convolutional layer of EfficientNet-B0
2. Perform forward pass → obtain score
3. Backpropagate score gradient to hooked layer
4. Compute channel-wise gradient mean (importance weights)
5. Weighted sum of activation maps → ReLU → normalize
6. Overlay heatmap on input spectrogram
7. Encode as base64 PNG for WebSocket transmission

---

## 10. Async Execution & Thread Isolation

### 10.1 Problem

FastAPI's event loop is single-threaded (asyncio). PyTorch inference is a blocking CPU/GPU operation. Running inference on the event loop blocks all other WebSocket connections.

### 10.2 Solution

```python
# Non-blocking inference via thread pool isolation
result = await asyncio.to_thread(
    run_inference,      # Blocking PyTorch function
    feature_tensor,     # Pre-computed on event loop
    model,              # Quantized model reference
    device              # Dynamic device
)
```

**Guarantees:**
- FastAPI event loop remains unblocked
- Multiple WebSocket connections serviced concurrently
- Thread pool bounded to prevent resource exhaustion
- GIL released during ONNX/PyTorch native operations

---

## 11. Scalability Considerations

| Dimension | v1.0 Strategy | Future Scaling |
|---|---|---|
| **Horizontal** | Single-instance, multi-connection | Kubernetes HPA with WebSocket-aware load balancer |
| **Vertical** | INT8 quantized CPU inference | NVIDIA TensorRT FP16 inference on GPU |
| **Storage** | In-memory Grad-CAM generation | Redis-cached heatmaps with TTL |
| **Monitoring** | Dashboard-level metrics | Prometheus + Grafana observability stack |
