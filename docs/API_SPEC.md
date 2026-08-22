# Detect-Synth — WebSocket API Specification

> ## ⚠️ Verify field values against `backend/config.py`
>
> The protocol shape is broadly correct, but threshold values quoted here may be
> stale. `backend/config.py` is the single source of truth, and the server now
> reports exactly the thresholds it applies (enforced by
> `tests/test_config_ssot.py`). Applied values: EMERGENCY 0.85, SYNTHETIC 0.70,
> SUSPICIOUS 0.55, Grad-CAM 0.75. `model_precision` reports `fp32`.


> **Document Version:** 1.0.0
> **Classification:** Internal — Engineering
> **Last Updated:** 2026-07-21
> **Protocol:** WebSocket (RFC 6455)
> **Base Path:** `ws://<host>:<port>/ws/v1/firewall`

---

## 1. Overview

Detect-Synth exposes a single full-duplex WebSocket endpoint for real-time audio streaming and classification. The protocol is designed for:

- **Binary inbound frames:** Raw linear PCM audio chunks
- **JSON outbound frames:** Classification verdicts with metadata
- **Persistent connections:** One connection per active call session
- **Stateful sessions:** Each connection maintains its own 3-chunk moving average window

---

## 2. Connection Lifecycle

```
Client                                          Server
  │                                                │
  │─── HTTP Upgrade: ws:///ws/v1/firewall ────────►│
  │                                                │
  │◄── 101 Switching Protocols ────────────────────│
  │                                                │
  │    ┌─ SESSION ACTIVE ─────────────────────┐    │
  │    │                                      │    │
  │────┤  Binary Frame (500ms PCM chunk) ─────┤───►│
  │    │                                      │    │
  │◄───┤  JSON Frame (verdict response)  ─────┤────│
  │    │                                      │    │
  │────┤  Binary Frame (next chunk) ──────────┤───►│
  │    │                                      │    │
  │◄───┤  JSON Frame (verdict response)  ─────┤────│
  │    │          ...repeats...               │    │
  │    └──────────────────────────────────────┘    │
  │                                                │
  │─── Close Frame (1000 Normal Closure) ─────────►│
  │                                                │
  │◄── Close Frame ACK ───────────────────────────│
  │                                                │
```

---

## 3. Endpoint Specification

### 3.1 WebSocket Endpoint

| Property | Value |
|---|---|
| **URL** | `ws://<host>:<port>/ws/v1/firewall` |
| **Secure URL** | `wss://<host>:<port>/ws/v1/firewall` |
| **Protocol** | WebSocket (RFC 6455) |
| **Direction** | Full-duplex (bidirectional) |
| **Authentication** | Bearer token via query parameter or first text frame (future v2.0) |

### 3.2 Connection Parameters

| Parameter | Type | Required | Default | Description |
|---|---|---|---|---|
| `sample_rate` | query int | No | `8000` | Audio sample rate in Hz |
| `chunk_ms` | query int | No | `500` | Chunk duration in milliseconds |
| `session_id` | query string | No | auto-generated UUID | Session identifier for logging |

**Example:**
```
ws://localhost:8000/ws/v1/firewall?sample_rate=8000&chunk_ms=500&session_id=call-abc-123
```

---

## 4. Inbound Frame Specification (Client → Server)

### 4.1 Binary Audio Frame

| Property | Specification |
|---|---|
| **Frame Type** | Binary (opcode 0x2) |
| **Encoding** | Raw Linear PCM |
| **Sample Format** | Signed 16-bit integer (int16, little-endian) |
| **Channels** | 1 (mono) |
| **Sample Rate** | 8000 Hz |
| **Chunk Duration** | 500ms |
| **Expected Frame Size** | 8000 bytes (4000 samples × 2 bytes/sample) |
| **Byte Order** | Little-endian (native) |

### 4.2 Frame Validation Rules

The server validates each inbound binary frame:

| Rule | Condition | Server Response |
|---|---|---|
| **Minimum size** | `len(frame) >= 1600` (100ms minimum) | Error JSON if violated |
| **Maximum size** | `len(frame) <= 16000` (1000ms maximum) | Error JSON if violated |
| **Even byte count** | `len(frame) % 2 == 0` | Error JSON if violated |
| **Expected size** | `len(frame) == 8000` | Warning logged if mismatched |

### 4.3 Frontend Audio Capture Reference

```javascript
// MediaRecorder API — 500ms chunk slicing
const stream = await navigator.mediaDevices.getUserMedia({
    audio: {
        sampleRate: 8000,
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true
    }
});

const mediaRecorder = new MediaRecorder(stream, {
    mimeType: 'audio/webm;codecs=pcm'
});

mediaRecorder.ondataavailable = async (event) => {
    if (event.data.size > 0 && ws.readyState === WebSocket.OPEN) {
        const arrayBuffer = await event.data.arrayBuffer();
        ws.send(arrayBuffer);  // Binary frame
    }
};

mediaRecorder.start(500);  // 500ms intervals
```

---

## 5. Outbound Frame Specification (Server → Client)

### 5.1 Verdict Response Schema

All server responses are JSON text frames with the following structure:

```json
{
    "version": "1.0",
    "session_id": "call-abc-123",
    "timestamp_utc": "2026-07-21T10:35:42.123456Z",
    "chunk_index": 7,
    "processing_time_ms": 38.4,
    "vad": {
        "is_speech": true,
        "speech_probability": 0.92
    },
    "classification": {
        "verdict": "GENUINE",
        "raw_score": 0.12,
        "smoothed_score": 0.15,
        "is_smoothed": true,
        "alert_level": "SECURE",
        "threshold_config": {
            "emergency": 0.98,
            "synthetic": 0.70,
            "gradcam": 0.75
        }
    },
    "explainability": {
        "gradcam_triggered": false,
        "gradcam_base64": null
    },
    "device_info": {
        "compute_device": "cuda",
        "model_precision": "int8"
    }
}
```

### 5.2 Field Definitions

| Field | Type | Description |
|---|---|---|
| `version` | string | API version identifier |
| `session_id` | string | Connection session identifier |
| `timestamp_utc` | string (ISO 8601) | Server-side UTC timestamp of processing completion |
| `chunk_index` | integer | Sequential chunk counter for this session (0-indexed) |
| `processing_time_ms` | float | Total server-side processing time in milliseconds |
| `vad.is_speech` | boolean | Whether Silero VAD detected speech in this chunk |
| `vad.speech_probability` | float [0.0–1.0] | VAD confidence score |
| `classification.verdict` | string enum | `"GENUINE"`, `"SYNTHETIC"`, or `"NO_SPEECH"` |
| `classification.raw_score` | float [0.0–1.0] | Raw model output (0.0 = genuine, 1.0 = synthetic) |
| `classification.smoothed_score` | float [0.0–1.0] | 3-chunk moving average score |
| `classification.is_smoothed` | boolean | `false` if emergency short-circuit was triggered |
| `classification.alert_level` | string enum | `"SECURE"`, `"WARNING"`, or `"CRITICAL"` |
| `explainability.gradcam_triggered` | boolean | Whether Grad-CAM was computed for this frame |
| `explainability.gradcam_base64` | string or null | Base64-encoded PNG heatmap (only when triggered) |
| `device_info.compute_device` | string | Active compute device (`cuda`, `mps`, or `cpu`) |
| `device_info.model_precision` | string | Model quantization level (`fp32` or `int8`) |

### 5.3 Response Variants

#### Genuine Audio (Clean Frame)

```json
{
    "version": "1.0",
    "session_id": "call-abc-123",
    "timestamp_utc": "2026-07-21T10:35:42.123456Z",
    "chunk_index": 7,
    "processing_time_ms": 32.1,
    "vad": {
        "is_speech": true,
        "speech_probability": 0.94
    },
    "classification": {
        "verdict": "GENUINE",
        "raw_score": 0.08,
        "smoothed_score": 0.11,
        "is_smoothed": true,
        "alert_level": "SECURE",
        "threshold_config": {
            "emergency": 0.98,
            "synthetic": 0.70,
            "gradcam": 0.75
        }
    },
    "explainability": {
        "gradcam_triggered": false,
        "gradcam_base64": null
    },
    "device_info": {
        "compute_device": "mps",
        "model_precision": "int8"
    }
}
```

#### Synthetic Threat Detected (Grad-CAM Triggered)

```json
{
    "version": "1.0",
    "session_id": "call-abc-123",
    "timestamp_utc": "2026-07-21T10:35:43.654321Z",
    "chunk_index": 9,
    "processing_time_ms": 47.8,
    "vad": {
        "is_speech": true,
        "speech_probability": 0.97
    },
    "classification": {
        "verdict": "SYNTHETIC",
        "raw_score": 0.89,
        "smoothed_score": 0.82,
        "is_smoothed": true,
        "alert_level": "WARNING",
        "threshold_config": {
            "emergency": 0.98,
            "synthetic": 0.70,
            "gradcam": 0.75
        }
    },
    "explainability": {
        "gradcam_triggered": true,
        "gradcam_base64": "iVBORw0KGgoAAAANSUhEUgAA..."
    },
    "device_info": {
        "compute_device": "cuda",
        "model_precision": "int8"
    }
}
```

#### Emergency Short-Circuit (Score ≥ 0.98)

```json
{
    "version": "1.0",
    "session_id": "call-abc-123",
    "timestamp_utc": "2026-07-21T10:35:44.789012Z",
    "chunk_index": 10,
    "processing_time_ms": 44.2,
    "vad": {
        "is_speech": true,
        "speech_probability": 0.99
    },
    "classification": {
        "verdict": "SYNTHETIC",
        "raw_score": 0.99,
        "smoothed_score": 0.99,
        "is_smoothed": false,
        "alert_level": "CRITICAL",
        "threshold_config": {
            "emergency": 0.98,
            "synthetic": 0.70,
            "gradcam": 0.75
        }
    },
    "explainability": {
        "gradcam_triggered": true,
        "gradcam_base64": "iVBORw0KGgoAAAANSUhEUgAA..."
    },
    "device_info": {
        "compute_device": "cuda",
        "model_precision": "int8"
    }
}
```

#### No Speech Detected (VAD Filtered)

```json
{
    "version": "1.0",
    "session_id": "call-abc-123",
    "timestamp_utc": "2026-07-21T10:35:41.000000Z",
    "chunk_index": 6,
    "processing_time_ms": 4.2,
    "vad": {
        "is_speech": false,
        "speech_probability": 0.12
    },
    "classification": {
        "verdict": "NO_SPEECH",
        "raw_score": 0.0,
        "smoothed_score": 0.0,
        "is_smoothed": false,
        "alert_level": "SECURE",
        "threshold_config": {
            "emergency": 0.98,
            "synthetic": 0.70,
            "gradcam": 0.75
        }
    },
    "explainability": {
        "gradcam_triggered": false,
        "gradcam_base64": null
    },
    "device_info": {
        "compute_device": "cpu",
        "model_precision": "int8"
    }
}
```

---

## 6. Error Handling

### 6.1 Error Response Schema

```json
{
    "version": "1.0",
    "error": {
        "code": "INVALID_FRAME_SIZE",
        "message": "Expected 8000 bytes (4000 int16 samples at 8kHz/500ms), received 6000 bytes.",
        "timestamp_utc": "2026-07-21T10:35:40.000000Z"
    }
}
```

### 6.2 Error Codes

| Code | HTTP Analog | Description | Recovery |
|---|---|---|---|
| `INVALID_FRAME_SIZE` | 400 | Binary frame size outside valid range | Adjust chunk duration or sample rate |
| `ODD_BYTE_COUNT` | 400 | Frame has odd byte count (invalid int16) | Ensure even-length PCM buffers |
| `INTERNAL_INFERENCE_ERROR` | 500 | Model inference failed unexpectedly | Retry; server logs contain stack trace |
| `SESSION_LIMIT_EXCEEDED` | 429 | Maximum concurrent connections reached | Wait and retry, or scale horizontally |
| `MODEL_NOT_LOADED` | 503 | Model weights not yet loaded at startup | Retry after server health check passes |

### 6.3 WebSocket Close Codes

| Code | Meaning | When Used |
|---|---|---|
| `1000` | Normal Closure | Client or server initiates clean shutdown |
| `1001` | Going Away | Server shutting down for maintenance |
| `1003` | Unsupported Data | Client sent text frame instead of binary |
| `1008` | Policy Violation | Authentication failure (future v2.0) |
| `1011` | Internal Error | Unrecoverable server-side failure |

---

## 7. Health Check Endpoint

### 7.1 HTTP GET `/health`

A synchronous HTTP endpoint for load balancer probes and orchestrator liveness checks.

**Request:**
```
GET /health HTTP/1.1
Host: localhost:8000
```

**Response (200 OK):**
```json
{
    "status": "healthy",
    "model_loaded": true,
    "vad_loaded": true,
    "compute_device": "cuda",
    "model_precision": "int8",
    "active_connections": 12,
    "uptime_seconds": 3842.5,
    "version": "1.0.0"
}
```

**Response (503 Service Unavailable):**
```json
{
    "status": "unhealthy",
    "model_loaded": false,
    "vad_loaded": true,
    "compute_device": "cpu",
    "error": "Model checkpoint file not found at ./weights/detect_synth_int8.pth"
}
```

---

## 8. Rate Limiting & Connection Bounds

| Parameter | Default | Configurable |
|---|---|---|
| Max concurrent WebSocket connections | 50 | `MAX_CONNECTIONS` env var |
| Max inbound frame rate per connection | 4 frames/sec | `MAX_FRAME_RATE` env var |
| Connection idle timeout | 300 seconds | `IDLE_TIMEOUT_SEC` env var |
| Max session duration | 3600 seconds | `MAX_SESSION_SEC` env var |

---

## 9. CORS & Security Headers

| Header | Value | Purpose |
|---|---|---|
| `Access-Control-Allow-Origin` | Configurable (default: `*`) | Cross-origin WebSocket connections |
| `X-Content-Type-Options` | `nosniff` | Prevent MIME sniffing |
| `X-Frame-Options` | `DENY` | Prevent clickjacking |
| `Strict-Transport-Security` | `max-age=31536000; includeSubDomains` | Enforce HTTPS (production) |
