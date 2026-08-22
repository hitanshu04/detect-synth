# Detect-Synth — Testing Strategy & QA Protocol

> ## ⚠️ Describes a test suite that was never built
>
> This document specified a test matrix (including INT8 quantization checks) that
> did not exist when it was written. A real suite now exists — **7 files, 42
> tests**, all runnable standalone without pytest — but it does not follow this
> matrix, and the INT8 cases are obsolete.
>
> Actual suites: `test_preprocessing_skew` (4), `test_config_ssot` (6),
> `test_model_lcnn` (7), `test_train_pipeline` (10), `test_evaluate` (5),
> `test_augmentation` (4), `test_feature_norm` (6).
> See [`../PROGRESS.md`](../PROGRESS.md) §2.


> **Document Version:** 1.0.0
> **Classification:** Internal — Engineering / QA
> **Last Updated:** 2026-07-21
> **Owner:** Detect-Synth Core Engineering

---

## 1. Testing Philosophy

Detect-Synth is a security-critical real-time system. Testing must validate:

1. **Correctness** — The model classifies audio accurately
2. **Performance** — The pipeline meets the ≤50ms latency budget
3. **Resilience** — The system handles malformed input, load spikes, and edge cases
4. **Determinism** — Given the same input, the pipeline produces the same output

---

## 2. Test Pyramid

```
                    ┌───────────┐
                    │  E2E      │   End-to-end WebSocket integration tests
                    │  Tests    │   (Frontend ↔ Backend full pipeline)
                   ┌┴───────────┴┐
                   │ Integration  │  Component interaction tests
                   │ Tests        │  (API ↔ Model ↔ Features)
                  ┌┴──────────────┴┐
                  │   Unit Tests    │  Isolated function/class tests
                  │                 │  (Each module independently)
                 ┌┴─────────────────┴┐
                 │  Static Analysis   │  Type checking, linting, formatting
                 │  & Linting         │  (mypy, ruff, black, eslint)
                 └────────────────────┘
```

---

## 3. Unit Tests

### 3.1 Feature Extraction (`backend/features.py`)

| Test ID | Test Case | Input | Expected Output | Assertion |
|---|---|---|---|---|
| FE-01 | Log-Mel shape | 4000-sample tensor | [1, 64, 32] | `assert output.shape == (1, 64, 32)` |
| FE-02 | LFCC shape (pre-interpolation) | 4000-sample tensor | [1, 40, T] | `assert output.shape[1] == 40` |
| FE-03 | LFCC interpolated shape | 4000-sample tensor | [1, 64, 32] | `assert output.shape == (1, 64, 32)` |
| FE-04 | Fused tensor shape | 4000-sample tensor | [2, 64, 32] | `assert output.shape == (2, 64, 32)` |
| FE-05 | Zero input handling | All-zero tensor | Valid tensor (no NaN/Inf) | `assert not torch.isnan(output).any()` |
| FE-06 | Determinism | Same input × 2 | Identical outputs | `assert torch.equal(out1, out2)` |
| FE-07 | Device agnostic | 4000-sample tensor | Output on same device as input | `assert output.device == input.device` |

### 3.2 Model Architecture (`backend/model.py`)

| Test ID | Test Case | Input | Expected Output | Assertion |
|---|---|---|---|---|
| MD-01 | Forward pass shape | [1, 2, 64, 32] tensor | Scalar output | `assert output.shape == (1, 1)` |
| MD-02 | Sigmoid range | Random tensor | Output in [0.0, 1.0] | `assert 0 <= output <= 1` |
| MD-03 | Batch processing | [8, 2, 64, 32] tensor | [8, 1] output | `assert output.shape == (8, 1)` |
| MD-04 | Parameter count | Model instance | <2M parameters | `assert count < 2_000_000` |
| MD-05 | INT8 quantization | FP32 model | Quantized model, same output shape | Shape preserved post-quantization |
| MD-06 | Gradient flow | Forward + backward | No zero gradients in trainable params | All gradients non-zero |
| MD-07 | Device agnostic | Model on dynamic device | Inference completes | No device mismatch errors |

### 3.3 Decision Router

| Test ID | Test Case | Input Score(s) | Expected Verdict | Notes |
|---|---|---|---|---|
| DR-01 | Emergency threshold | 0.99 | SYNTHETIC + CRITICAL | Short-circuit, no smoothing |
| DR-02 | Clean frame | 0.10 | GENUINE + SECURE | Low score, smoothed |
| DR-03 | Borderline synthetic | [0.75, 0.72, 0.68] | SYNTHETIC + WARNING | Smoothed average ≥0.70 |
| DR-04 | Single spike | [0.05, 0.85, 0.05] | GENUINE | Smoothed to ~0.32, below threshold |
| DR-05 | Grad-CAM trigger | 0.78 | `trigger_gradcam = True` | Score ≥ 0.75 |
| DR-06 | Grad-CAM skip | 0.50 | `trigger_gradcam = False` | Score < 0.75 |
| DR-07 | Window reset on emergency | [0.5, 0.5, 0.99, 0.3] | Window cleared after 0.99 | Moving average resets |

### 3.4 Zero-Copy Pipeline

| Test ID | Test Case | Assertion |
|---|---|---|
| ZC-01 | `np.frombuffer` shares memory | `np_array.base is raw_bytes` or no copy flag |
| ZC-02 | `torch.from_numpy` shares memory | Modifying numpy array reflects in tensor |
| ZC-03 | Correct int16 → float32 conversion | Values in [-1.0, 1.0] after division by 32768.0 |
| ZC-04 | Even byte count enforcement | Odd-length bytes raise validation error |

### 3.5 RMS Normalization

| Test ID | Test Case | Assertion |
|---|---|---|
| RN-01 | Normalized signal has unit RMS | `abs(rms(output) - 1.0) < epsilon` |
| RN-02 | Zero signal handling | No division by zero (ε guard) |
| RN-03 | Loud vs quiet input | Both produce similar RMS after normalization |

---

## 4. Integration Tests

### 4.1 Feature → Model Pipeline

| Test ID | Test Case | Description |
|---|---|---|
| IT-01 | End-to-end forward pass | Raw 4000-sample audio → features → model → score |
| IT-02 | VAD → Feature gate | Silent audio → VAD filters → no feature extraction triggered |
| IT-03 | Grad-CAM integration | Score ≥ 0.75 → Grad-CAM produces valid base64 PNG |
| IT-04 | Grad-CAM skip | Score < 0.75 → Grad-CAM returns None, no backward pass |

### 4.2 WebSocket API Integration

| Test ID | Test Case | Description |
|---|---|---|
| WS-01 | Binary frame → JSON verdict | Send valid PCM bytes, receive JSON response |
| WS-02 | Malformed frame → error JSON | Send 7999 bytes (odd), receive error response |
| WS-03 | Oversized frame → error JSON | Send 20000 bytes, receive INVALID_FRAME_SIZE |
| WS-04 | Concurrent connections | Open 10 connections simultaneously, all receive verdicts |
| WS-05 | Connection lifecycle | Open → send frames → close cleanly (code 1000) |
| WS-06 | Health endpoint | GET /health returns 200 with model_loaded=true |

---

## 5. Performance Tests

### 5.1 Latency Validation

| Test ID | Metric | Target | Method |
|---|---|---|---|
| PT-01 | Single-frame p50 latency | ≤35ms | 1000 frames, measure median |
| PT-02 | Single-frame p99 latency | ≤50ms | 1000 frames, measure 99th percentile |
| PT-03 | Grad-CAM frame p50 latency | ≤55ms | 100 threat frames, measure median |
| PT-04 | Feature extraction p95 | ≤8ms | Isolated feature benchmark |
| PT-05 | CNN-TCN inference p95 | ≤25ms | Isolated model benchmark |

### 5.2 Throughput Validation

| Test ID | Condition | Target |
|---|---|---|
| TP-01 | Single connection sustained throughput | ≥4 frames/sec |
| TP-02 | 50 concurrent connections, all active | ≥2 frames/sec/connection |
| TP-03 | Connection establishment time | ≤100ms per new connection |

### 5.3 Stress Testing

| Test ID | Condition | Success Criteria |
|---|---|---|
| ST-01 | 100 simultaneous connections | No crashes, latency degrades gracefully |
| ST-02 | Rapid connect/disconnect cycling | No resource leaks (file descriptors, memory) |
| ST-03 | 1-hour sustained load (50 connections) | Stable latency, no memory growth |

---

## 6. Model Validation Tests

### 6.1 Quantization Validation

| Test ID | Test Case | Acceptance Criterion |
|---|---|---|
| QV-01 | EER delta (FP32 vs INT8) | ≤0.5% degradation |
| QV-02 | AUC delta | ≤0.005 degradation |
| QV-03 | Score correlation | Pearson r ≥ 0.995 between FP32 and INT8 scores |
| QV-04 | Latency improvement | INT8 at least 30% faster than FP32 on CPU |

### 6.2 Robustness Tests

| Test ID | Condition | Acceptance Criterion |
|---|---|---|
| RB-01 | G.711 μ-law degraded audio | EER ≤5.0% |
| RB-02 | 5% packet loss | EER ≤6.5% |
| RB-03 | 20dB SNR noise | EER ≤7.0% |
| RB-04 | ±6dB gain variation | EER variance ≤1.0% |

---

## 7. CI/CD Integration

### 7.1 Pipeline Stages

```yaml
# .github/workflows/ci.yml
stages:
  lint:
    - ruff check backend/          # Python linting
    - mypy backend/ --strict       # Type checking
    - black --check backend/       # Formatting
    - eslint frontend/             # JS/JSX linting

  unit_test:
    - pytest tests/unit/ -v --cov=backend --cov-report=xml
    # Coverage threshold: ≥85% line coverage

  integration_test:
    - pytest tests/integration/ -v
    # Requires model weights (downloaded from artifact storage)

  performance_test:
    - pytest tests/performance/ -v --benchmark-only
    # Runs latency and throughput benchmarks
    # Fails if p99 latency > 50ms

  security_scan:
    - pip-audit                    # Python dependency vulnerabilities
    - npm audit                    # JS dependency vulnerabilities
    - bandit -r backend/           # Python security linting
```

### 7.2 Coverage Requirements

| Component | Minimum Coverage |
|---|---|
| `backend/features.py` | 90% |
| `backend/model.py` | 85% |
| `backend/main.py` | 80% |
| `backend/config.py` | 95% |
| **Overall** | **85%** |

---

## 8. Test Data Management

### 8.1 Test Fixtures

```
tests/
├── fixtures/
│   ├── genuine_8khz_500ms.pcm      # Real human speech, 8kHz, 500ms
│   ├── synthetic_8khz_500ms.pcm    # TTS-generated speech, 8kHz, 500ms
│   ├── silence_8khz_500ms.pcm      # Pure silence (all zeros)
│   ├── noise_8khz_500ms.pcm        # Random noise, no speech
│   ├── clipped_8khz_500ms.pcm      # Clipped/distorted audio
│   └── short_8khz_100ms.pcm        # Undersized chunk (edge case)
├── unit/
├── integration/
└── performance/
```

### 8.2 Synthetic Test Data Generation

```python
import numpy as np

def generate_test_pcm(duration_ms: int = 500, sample_rate: int = 8000) -> bytes:
    """Generate a synthetic test audio chunk (sine wave)."""
    n_samples = int(sample_rate * duration_ms / 1000)
    t = np.linspace(0, duration_ms / 1000, n_samples, dtype=np.float32)
    # 440Hz sine wave (A4 note) at 50% amplitude
    signal = (0.5 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
    return signal.tobytes()
```
