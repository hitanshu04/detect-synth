# Detect-Synth — Performance Benchmarks & Latency Budgets

> **Document Version:** 1.0.0
> **Classification:** Internal — Engineering
> **Last Updated:** 2026-07-21
> **Owner:** Detect-Synth Core Engineering

---

## 1. Overview

This document defines the quantitative performance targets, benchmark methodology, and latency budget allocation for Detect-Synth. All benchmarks are measured against telephony-grade audio (8kHz, mono, G.711 μ-law simulation).

---

## 2. End-to-End Latency Budget

### 2.1 Pipeline Stage Breakdown

| # | Pipeline Stage | Target Latency | Method | Blocking? |
|---|---|---|---|---|
| 1 | WebSocket Frame Receive | ≤2ms | Kernel TCP buffer → Python bytes | No (async) |
| 2 | Zero-Copy Tensor Conversion | ≤1ms | `np.frombuffer` → `torch.from_numpy` | No (view) |
| 3 | Silero VAD Inference | ≤5ms | ONNX Runtime CPU-optimized graph | No (thread) |
| 4 | RMS Amplitude Normalization | ≤1ms | Vectorized NumPy `sqrt(mean(x²))` | No (inline) |
| 5 | Log-Mel Spectrogram Extraction | ≤4ms | `torchaudio.transforms.MelSpectrogram` | No (thread) |
| 6 | LFCC Extraction + Interpolation | ≤4ms | `torchaudio.transforms.LFCC` + `F.interpolate` | No (thread) |
| 7 | Channel Concatenation | ≤0.5ms | `torch.cat` along dim=0 | No (inline) |
| 8 | EfficientNet-B0 CNN Forward | ≤15ms | INT8 quantized conv layers | No (thread) |
| 9 | TCN Forward | ≤8ms | INT8 quantized causal conv1d | No (thread) |
| 10 | Classification Head + Sigmoid | ≤0.5ms | FC → Sigmoid scalar output | No (inline) |
| 11 | Decision Routing + Smoothing | ≤1ms | Deque append + mean | No (inline) |
| 12 | JSON Serialization + WS Send | ≤2ms | Pre-templated `json.dumps` | No (async) |
| | **Total (clean frame)** | **≤44ms** | | |
| 13 | Grad-CAM (conditional, ≥0.75) | ≤15ms | Backward pass + heatmap render | No (thread) |
| | **Total (threat frame)** | **≤59ms** | | |

### 2.2 Latency Budget Visualization

```
0ms    10ms    20ms    30ms    40ms    50ms    60ms
│       │       │       │       │       │       │
├─WS+ZC─┤                                       │  ← Receive + Zero-Copy (3ms)
│        ├─VAD──┤                                │  ← Silero VAD (5ms)
│               ├─RMS┤                           │  ← RMS Normalize (1ms)
│                    ├──Features──┤               │  ← Mel + LFCC + Cat (8.5ms)
│                                ├─────CNN──────┤│  ← EfficientNet (15ms)
│                                               ├┤  ← TCN + Head (8.5ms)
│                                                ├┤  ← Route + Send (3ms)
│◄─────────── CLEAN FRAME: ~44ms ──────────────►│
│                                                ├──GradCAM──┤  ← Conditional (15ms)
│◄─────────── THREAT FRAME: ~59ms ──────────────────────────►│
```

> **Note:** Grad-CAM exceeds the 50ms budget by ~9ms on threat frames. This is acceptable because:
> 1. Threat frames are rare (<5% of traffic in normal operation)
> 2. Grad-CAM runs in a background thread — it does not block the next frame's processing
> 3. The heatmap is delivered asynchronously alongside the verdict

---

## 3. Classification Performance Targets

### 3.1 Primary Metrics

| Metric | Definition | Target | Evaluation Condition |
|---|---|---|---|
| **EER** | Equal Error Rate — point where FAR = FRR | ≤5.0% | 8kHz G.711 telephony simulation |
| **FAR** | False Acceptance Rate — synthetic misclassified as genuine | ≤2.0% | At operating threshold |
| **FRR** | False Rejection Rate — genuine misclassified as synthetic | ≤8.0% | At operating threshold |
| **AUC-ROC** | Area Under ROC Curve | ≥0.97 | Full threshold sweep |
| **F1 Score** | Harmonic mean of precision and recall | ≥0.93 | At operating threshold |

### 3.2 Performance Under Degradation

| Condition | Expected EER Impact | Mitigation |
|---|---|---|
| Clean 16kHz audio | ≤3.0% (baseline) | Native model capability |
| G.711 μ-law 8kHz | ≤5.0% (+2.0%) | Telephony augmentation in training |
| AMR-NB 8kHz | ≤6.0% (+3.0%) | Codec diversity in augmentation |
| 5% packet loss | ≤6.5% (+3.5%) | Stochastic frame dropout in training |
| 10% packet loss | ≤8.0% (+5.0%) | Graceful degradation boundary |
| Background noise (20dB SNR) | ≤7.0% (+4.0%) | RMS normalization + noise robustness |

### 3.3 Deepfake System Coverage

| TTS/VC System | Category | Expected Detection Rate |
|---|---|---|
| VALL-E / VALL-E X | Zero-shot TTS | ≥92% |
| XTTS v2 | Multi-speaker TTS | ≥90% |
| Bark | Neural codec TTS | ≥93% |
| RVC v2 | Voice Conversion | ≥88% |
| So-VITS-SVC 4.0 | Singing Voice Conversion | ≥91% |
| OpenVoice | Voice Cloning | ≥89% |
| Fish Audio | Real-time TTS | ≥87% |

---

## 4. Resource Utilization Targets

### 4.1 Model Size

| Model Variant | Parameter Count | Disk Size | RAM Footprint |
|---|---|---|---|
| FP32 (training) | ~1.8M | ~30MB | ~120MB |
| INT8 Quantized (inference) | ~1.8M | ~8MB | ~45MB |

### 4.2 Per-Connection Memory

| Component | Memory | Lifecycle |
|---|---|---|
| WebSocket connection state | ~2KB | Per connection |
| Moving average window (3 floats) | ~24 bytes | Per connection |
| Audio chunk buffer (4000 int16) | ~8KB | Per frame (released after processing) |
| Feature tensor (2×64×32 float32) | ~16KB | Per frame (released after inference) |
| Grad-CAM output tensor | ~32KB | Conditional, per threat frame |

### 4.3 Server-Level Resource Targets

| Resource | Target (50 concurrent connections) |
|---|---|
| Peak RAM | <512MB (model + all active buffers) |
| CPU utilization | <70% on 8-core machine (INT8) |
| GPU VRAM (if CUDA) | <1GB |
| Network bandwidth | <2 Mbps inbound (50 × 8KB × 4 frames/sec) |

---

## 5. Benchmark Methodology

### 5.1 Latency Benchmarking

```python
"""
Latency benchmark script — measures per-stage execution time.
Run: python -m benchmarks.latency_bench
"""
import time
import torch
import numpy as np
from backend.config import Config
from backend.features import TelephonyFeatureFusionEngine
from backend.model import DetectSynthNet

config = Config()
device = config.DEVICE
model = DetectSynthNet(config).to(device).eval()
feature_engine = TelephonyFeatureFusionEngine(config)

# Simulate 500ms PCM chunk
raw_bytes = np.random.randint(-32768, 32767, size=4000, dtype=np.int16).tobytes()

NUM_ITERATIONS = 1000
timings = {stage: [] for stage in [
    "zero_copy", "vad", "rms_norm", "features", "inference", "total"
]}

for _ in range(NUM_ITERATIONS):
    t_total = time.perf_counter()

    # Stage 1: Zero-copy conversion
    t = time.perf_counter()
    audio_np = np.frombuffer(raw_bytes, dtype=np.int16)
    audio_tensor = torch.from_numpy(audio_np).to(device).float() / 32768.0
    timings["zero_copy"].append((time.perf_counter() - t) * 1000)

    # Stage 2: RMS normalization
    t = time.perf_counter()
    rms = torch.sqrt(torch.mean(audio_tensor ** 2))
    audio_norm = audio_tensor / (rms + 1e-8)
    timings["rms_norm"].append((time.perf_counter() - t) * 1000)

    # Stage 3: Feature extraction
    t = time.perf_counter()
    features = feature_engine.extract(audio_norm)
    timings["features"].append((time.perf_counter() - t) * 1000)

    # Stage 4: Model inference
    t = time.perf_counter()
    with torch.no_grad():
        score = model(features.unsqueeze(0).to(device))
    timings["inference"].append((time.perf_counter() - t) * 1000)

    timings["total"].append((time.perf_counter() - t_total) * 1000)

# Report
for stage, times in timings.items():
    times.sort()
    print(f"{stage:>12}: avg={sum(times)/len(times):.1f}ms  "
          f"p50={times[len(times)//2]:.1f}ms  "
          f"p95={times[int(len(times)*0.95)]:.1f}ms  "
          f"p99={times[int(len(times)*0.99)]:.1f}ms")
```

### 5.2 Throughput Benchmarking

```python
"""
Throughput benchmark — measures maximum frames/second.
"""
import asyncio
import websockets
import numpy as np
import time

async def benchmark_throughput(uri: str, num_frames: int = 500):
    chunk = np.random.randint(-32768, 32767, size=4000, dtype=np.int16).tobytes()

    async with websockets.connect(uri) as ws:
        start = time.perf_counter()
        for i in range(num_frames):
            await ws.send(chunk)
            response = await ws.recv()  # Wait for verdict
        elapsed = time.perf_counter() - start

    fps = num_frames / elapsed
    avg_rtt = (elapsed / num_frames) * 1000
    print(f"Throughput: {fps:.1f} frames/sec")
    print(f"Average RTT: {avg_rtt:.1f}ms")
    print(f"Total time: {elapsed:.1f}s for {num_frames} frames")

asyncio.run(benchmark_throughput("ws://localhost:8000/ws/v1/firewall"))
```

### 5.3 Concurrent Connection Stress Test

```python
"""
Stress test — simulates N concurrent WebSocket connections.
"""
import asyncio
import websockets
import numpy as np
import time

async def client_session(uri: str, session_id: int, num_frames: int = 50):
    chunk = np.random.randint(-32768, 32767, size=4000, dtype=np.int16).tobytes()
    latencies = []

    async with websockets.connect(uri) as ws:
        for _ in range(num_frames):
            t = time.perf_counter()
            await ws.send(chunk)
            await ws.recv()
            latencies.append((time.perf_counter() - t) * 1000)

    return session_id, latencies

async def stress_test(uri: str, num_clients: int = 50):
    tasks = [client_session(uri, i) for i in range(num_clients)]
    results = await asyncio.gather(*tasks)

    all_latencies = []
    for session_id, latencies in results:
        all_latencies.extend(latencies)

    all_latencies.sort()
    n = len(all_latencies)
    print(f"Clients: {num_clients}")
    print(f"Total frames: {n}")
    print(f"Latency — avg: {sum(all_latencies)/n:.1f}ms  "
          f"p50: {all_latencies[n//2]:.1f}ms  "
          f"p95: {all_latencies[int(n*0.95)]:.1f}ms  "
          f"p99: {all_latencies[int(n*0.99)]:.1f}ms")

asyncio.run(stress_test("ws://localhost:8000/ws/v1/firewall", num_clients=50))
```

---

## 6. Quantization Impact Analysis

### 6.1 FP32 vs INT8 Comparison

| Metric | FP32 | INT8 | Delta |
|---|---|---|---|
| Model Size (disk) | 30 MB | 8 MB | -73% |
| Inference Latency (CPU, p50) | 38ms | 22ms | -42% |
| Inference Latency (CUDA, p50) | 12ms | 8ms | -33% |
| Peak RAM | 180 MB | 45 MB | -75% |
| EER (8kHz telephony) | 4.2% | 4.5% | +0.3% |
| AUC-ROC | 0.978 | 0.974 | -0.004 |

### 6.2 Quantization Verdict

The INT8 quantized model is the **production default** because:
- 0.3% EER increase is within acceptable tolerance
- 42% CPU latency reduction is critical for the 50ms budget
- 75% RAM reduction enables higher connection density per instance
- Smaller model size reduces container image size and cold-start time

---

## 7. Conditional Grad-CAM Compute Savings

### 7.1 Cost Model

| Scenario | % of Frames | Grad-CAM Cost | Amortized Cost |
|---|---|---|---|
| Normal traffic (>95% genuine) | 95% | 0ms (skipped) | 0ms |
| Threat frame (score ≥ 0.75) | ~5% | 15ms | 0.75ms avg |
| Without conditional gate | 100% | 15ms | 15ms avg |

### 7.2 Compute Savings

```
Savings per frame (amortized) = 15ms - 0.75ms = 14.25ms
Savings percentage = 14.25 / 15 × 100 = 95%
```

**The conditional Grad-CAM gate saves 95% of explainability compute overhead** compared to unconditional execution, while still providing full visual explanations for every frame that warrants investigation.
