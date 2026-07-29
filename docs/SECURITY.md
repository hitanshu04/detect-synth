# Detect-Synth — Security Architecture & Threat Model

> **Document Version:** 1.0.0
> **Classification:** Internal — Security Engineering
> **Last Updated:** 2026-07-21
> **Owner:** Detect-Synth Core Engineering

---

## 1. Security Overview

Detect-Synth is a security-critical component operating inline on voice authentication pipelines. This document defines the threat model, attack surface, defense mechanisms, and security policies governing the system.

---

## 2. Threat Model

### 2.1 Trust Boundaries

```
┌─────────────────────────────────────────────────────────────┐
│                    UNTRUSTED ZONE                            │
│                                                             │
│  ┌─────────────────┐    ┌─────────────────────────────────┐│
│  │ Caller (genuine  │    │ Attacker (synthetic voice,      ││
│  │ or malicious)    │    │ replay, adversarial audio)      ││
│  └────────┬────────┘    └────────┬────────────────────────┘│
│           │                      │                          │
└───────────┼──────────────────────┼──────────────────────────┘
            │                      │
            ▼                      ▼
┌───────────────────────────────────────────────────┐
│              TRUST BOUNDARY (Network Edge)         │
│         TLS Termination / WebSocket Upgrade        │
└───────────────────────┬───────────────────────────┘
                        │
                        ▼
┌───────────────────────────────────────────────────┐
│              SEMI-TRUSTED ZONE                     │
│                                                    │
│  ┌──────────────────────────────────────────────┐ │
│  │        Next.js Frontend Dashboard             │ │
│  │    (Browser-side audio capture & display)     │ │
│  └──────────────────┬───────────────────────────┘ │
│                     │                              │
└─────────────────────┼──────────────────────────────┘
                      │ WebSocket (Binary PCM)
                      ▼
┌───────────────────────────────────────────────────┐
│              TRUSTED ZONE                          │
│                                                    │
│  ┌──────────────────────────────────────────────┐ │
│  │    FastAPI Backend + ML Inference Engine       │ │
│  │    (Classification, VAD, Grad-CAM)            │ │
│  └──────────────────────────────────────────────┘ │
│                                                    │
└────────────────────────────────────────────────────┘
```

### 2.2 Threat Actors

| Actor | Capability | Motivation |
|---|---|---|
| **Script Kiddie** | Pre-recorded deepfake audio replayed via line-in | Financial fraud, account takeover |
| **Sophisticated Attacker** | Real-time voice conversion pipeline during live call | Targeted identity impersonation |
| **Advanced Persistent Threat** | Custom adversarial audio crafted to evade detection | Espionage, high-value target compromise |
| **Insider Threat** | Access to model weights or API endpoints | Model theft, threshold tampering |

### 2.3 Attack Vectors

| # | Attack Vector | Severity | Likelihood | Description |
|---|---|---|---|---|
| AV-01 | **Synthetic voice injection** | Critical | High | Core threat — TTS/VC audio injected into voice auth pipeline |
| AV-02 | **Replay attack** | High | High | Pre-recorded genuine or deepfake audio played back |
| AV-03 | **Adversarial perturbation** | High | Low | Imperceptible noise added to synthetic audio to reduce detection score |
| AV-04 | **WebSocket flood** | Medium | Medium | Massive connection/frame bombardment to exhaust resources |
| AV-05 | **Malformed frame injection** | Medium | Low | Corrupted binary frames to crash parser or trigger undefined behavior |
| AV-06 | **Model extraction** | High | Low | Repeated queries to reverse-engineer model decision boundaries |
| AV-07 | **Threshold probing** | Medium | Medium | Iterative score observation to find evasion sweet spots |
| AV-08 | **Man-in-the-middle** | Critical | Low | Intercept/modify WebSocket frames in transit |

---

## 3. Defense Mechanisms

### 3.1 Input Validation & Sanitization

```python
def validate_audio_frame(frame: bytes) -> bool:
    """
    Server-side binary frame validation.
    All checks execute before any ML processing.
    """
    # 1. Size bounds check
    if len(frame) < 1600 or len(frame) > 16000:
        raise FrameValidationError("INVALID_FRAME_SIZE")

    # 2. Even byte count (int16 alignment)
    if len(frame) % 2 != 0:
        raise FrameValidationError("ODD_BYTE_COUNT")

    # 3. Zero-content guard (all-zeros indicates dead channel)
    samples = np.frombuffer(frame, dtype=np.int16)
    if np.all(samples == 0):
        return False  # Drop silently — not an error, but not useful

    # 4. Amplitude sanity (detect clipping or overflow)
    if np.max(np.abs(samples)) == 32767:
        log.warning("Clipped audio detected — possible injection artifact")

    return True
```

### 3.2 Rate Limiting

| Control | Default | Purpose |
|---|---|---|
| Max concurrent connections | 50 | Prevent resource exhaustion |
| Max frames per second per connection | 4 | Prevent frame flooding (500ms chunks = 2 fps normal) |
| Connection idle timeout | 300s | Release stale connections |
| Max session duration | 3600s | Prevent indefinite resource holding |

### 3.3 Transport Security

| Layer | Mechanism | Configuration |
|---|---|---|
| **Encryption in transit** | TLS 1.3 via `wss://` | Required in production |
| **Certificate validation** | X.509 server certificates | Standard CA chain validation |
| **HSTS** | `Strict-Transport-Security` header | `max-age=31536000; includeSubDomains` |
| **Frame origin validation** | CORS origin whitelist | Dashboard domain only |

### 3.4 Anti-Model-Extraction Measures

| Measure | Implementation |
|---|---|
| **Score rounding** | Output scores rounded to 2 decimal places (limits gradient estimation precision) |
| **Rate limiting** | Per-connection frame rate caps prevent rapid query probing |
| **No raw logit exposure** | Only post-sigmoid scores exposed; no access to internal activations |
| **Session logging** | All queries logged with session ID for anomaly detection |

### 3.5 Memory Safety

| Mechanism | Purpose |
|---|---|
| `np.frombuffer` bounds | Prevents buffer overread from undersized frames |
| `dtype=np.int16` enforcement | Prevents type confusion from arbitrary binary data |
| Tensor shape validation | Asserts expected shapes before model forward pass |
| `torch.no_grad()` inference | Prevents accidental gradient accumulation (memory leak) |
| Connection-scoped state | Each WebSocket connection has isolated state; no cross-contamination |

---

## 4. Data Privacy & Handling

### 4.1 Audio Data Policy

| Policy | Implementation |
|---|---|
| **No audio storage** | Raw audio bytes are processed in-memory and immediately discarded |
| **No audio logging** | Audio content is never written to log files |
| **Stateless inference** | Each frame is classified independently; no persistent audio buffer |
| **Grad-CAM heatmaps** | Generated from feature tensors, not raw audio — original speech is not recoverable |

### 4.2 Metadata Logging

The following metadata IS logged for security monitoring and audit:

```json
{
    "session_id": "call-abc-123",
    "timestamp_utc": "2026-07-21T10:35:42.123456Z",
    "chunk_index": 7,
    "verdict": "SYNTHETIC",
    "raw_score": 0.89,
    "processing_time_ms": 47.8,
    "client_ip": "redacted_hash",
    "frame_size_bytes": 8000
}
```

**NOT logged:** Raw audio bytes, decoded waveforms, intermediate feature tensors.

---

## 5. Incident Response

### 5.1 Severity Levels

| Level | Condition | Response Time | Action |
|---|---|---|---|
| **P0 — Critical** | Model bypass confirmed (synthetic audio consistently scores <0.5) | Immediate | Emergency model retraining; manual review of all active sessions |
| **P1 — High** | Sustained latency >100ms or connection failures | <1 hour | Scale horizontally; investigate bottleneck |
| **P2 — Medium** | Elevated false positive rate (FRR >10%) | <4 hours | Threshold recalibration; data drift analysis |
| **P3 — Low** | Non-critical configuration warning | <24 hours | Scheduled maintenance |

### 5.2 Response Procedures

1. **Detection:** Automated alerting on latency, error rate, and score distribution anomalies
2. **Containment:** Circuit-breaker fallback to allow-all mode with logging (prevent call disruption)
3. **Investigation:** Query session logs for affected time window; replay against updated model
4. **Remediation:** Model retrain, threshold adjustment, or infrastructure scaling
5. **Post-mortem:** Document root cause, timeline, and preventive measures

---

## 6. Compliance Considerations

| Framework | Relevance | Detect-Synth Compliance |
|---|---|---|
| **GDPR** | Audio is personal data | No storage, no logging of audio content |
| **PCI DSS** | Telephony in financial services | TLS encryption, access control, audit logging |
| **SOC 2** | Service organization controls | Availability, processing integrity, confidentiality |
| **ISO 27001** | Information security management | Risk-based security controls documented |

---

## 7. Security Review Schedule

| Activity | Frequency | Owner |
|---|---|---|
| Penetration testing (WebSocket endpoint) | Quarterly | Security team |
| Model robustness evaluation (adversarial audio) | After every retraining | ML engineering |
| Dependency vulnerability scan | Weekly (automated) | CI/CD pipeline |
| Access control review | Semi-annually | Security team |
| Incident response drill | Annually | Security + Engineering |
