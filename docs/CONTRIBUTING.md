# Detect-Synth — Contributing Guidelines

> **Document Version:** 1.0.0
> **Last Updated:** 2026-07-21
> **Owner:** Detect-Synth Core Engineering

---

## 1. Code of Conduct

All contributors are expected to maintain professional, respectful, and constructive interactions. This project prioritizes technical excellence and security-first engineering.

---

## 2. Development Workflow

### 2.1 Branch Strategy

```
main              ← Production-ready, protected
  │
  ├── develop     ← Integration branch, CI-validated
  │     │
  │     ├── feature/DS-001-add-amr-codec-augmentation
  │     ├── feature/DS-002-dashboard-timeline-chart
  │     ├── fix/DS-003-websocket-idle-timeout
  │     └── perf/DS-004-reduce-mel-extraction-latency
  │
  └── release/v1.1.0  ← Release candidate, freeze for QA
```

### 2.2 Branch Naming

| Prefix | Use Case | Example |
|---|---|---|
| `feature/` | New functionality | `feature/DS-010-batch-inference-mode` |
| `fix/` | Bug fixes | `fix/DS-011-gradcam-nan-on-silence` |
| `perf/` | Performance optimization | `perf/DS-012-tcn-kernel-fusion` |
| `docs/` | Documentation updates | `docs/DS-013-update-api-spec` |
| `refactor/` | Code restructuring (no behavior change) | `refactor/DS-014-extract-vad-module` |

### 2.3 Commit Message Format

```
<type>(<scope>): <description>

[optional body]

[optional footer]
```

**Types:** `feat`, `fix`, `perf`, `docs`, `refactor`, `test`, `chore`

**Examples:**
```
feat(model): add dilated TCN temporal head to DetectSynthNet
fix(main): resolve WebSocket frame validation for odd byte counts
perf(features): fuse Mel and LFCC computation to reduce extraction time by 15%
docs(api): document Grad-CAM conditional trigger threshold
test(router): add unit tests for emergency short-circuit path
```

---

## 3. Code Standards

### 3.1 Python (Backend)

| Standard | Tool | Configuration |
|---|---|---|
| **Formatting** | `black` | Line length: 100, target: py311 |
| **Linting** | `ruff` | Rules: E, F, W, I, N, UP, B, SIM |
| **Type Checking** | `mypy --strict` | All functions must have type annotations |
| **Security** | `bandit` | No known vulnerability patterns |
| **Import Sorting** | `ruff` (isort-compatible) | Sections: stdlib, third-party, local |

### 3.2 JavaScript/JSX (Frontend)

| Standard | Tool | Configuration |
|---|---|---|
| **Formatting** | `prettier` | Semi: true, singleQuote: true |
| **Linting** | `eslint` | Extends: next/core-web-vitals |
| **Type Safety** | JSDoc annotations | All component props documented |

### 3.3 Mandatory Engineering Rules

1. **Hardware Agnostic:** Never hardcode `.cuda()`. Always use dynamic device resolution:
   ```python
   device = torch.device(
       "cuda" if torch.cuda.is_available()
       else "mps" if torch.backends.mps.is_available()
       else "cpu"
   )
   ```

2. **Conditional Grad-CAM:** The backward pass must ONLY execute when `score >= 0.75`:
   ```python
   gradcam_result = generate_gradcam(model, tensor, score) if score >= 0.75 else None
   ```

3. **Zero-Copy Ingestion:** Audio bytes must be wrapped via `np.frombuffer` — never `np.array()` or `np.copy()`.

4. **Async Isolation:** All blocking inference calls must be wrapped in `asyncio.to_thread()`.

5. **Type Annotations:** Every function must have complete type annotations (Python 3.10+ syntax).

---

## 4. Pull Request Process

### 4.1 PR Template

```markdown
## Description
[What does this PR do?]

## Type
- [ ] Feature
- [ ] Bug fix
- [ ] Performance improvement
- [ ] Documentation
- [ ] Refactor

## Checklist
- [ ] Unit tests added/updated
- [ ] Integration tests pass
- [ ] Latency benchmark passes (p99 ≤ 50ms)
- [ ] No hardcoded `.cuda()` calls
- [ ] Type annotations complete
- [ ] Documentation updated if API changed
- [ ] Grad-CAM remains conditional (score ≥ 0.75)

## Testing
[How was this tested?]

## Latency Impact
[Does this change affect the latency budget? If so, how?]
```

### 4.2 Review Requirements

| Condition | Reviewers Required |
|---|---|
| Any change to `backend/model.py` | 2 (ML engineer + senior engineer) |
| Any change to `backend/main.py` | 2 (backend engineer + security review) |
| Documentation only | 1 |
| Performance optimization | 2 (include benchmark results in PR) |
| Threshold or config change | 2 + product owner approval |

### 4.3 Merge Criteria

- [ ] All CI checks pass (lint, test, benchmark, security)
- [ ] Required reviewers approved
- [ ] No unresolved comments
- [ ] Branch is up to date with `develop`
- [ ] Coverage has not decreased

---

## 5. Local Development Checklist

```bash
# 1. Create virtual environment
python3 -m venv .venv && source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt
pip install -r requirements-dev.txt  # Includes test/lint tools

# 3. Run linting
ruff check backend/
mypy backend/ --strict
black --check backend/

# 4. Run unit tests
pytest tests/unit/ -v --cov=backend

# 5. Run integration tests
pytest tests/integration/ -v

# 6. Run latency benchmark
python -m benchmarks.latency_bench

# 7. Start dev server
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

---

## 6. Reporting Issues

### 6.1 Bug Report Template

```markdown
**Environment:** [OS, Python version, PyTorch version, device (cuda/mps/cpu)]
**Steps to Reproduce:**
1. ...
2. ...
**Expected Behavior:** ...
**Actual Behavior:** ...
**Logs/Stack Trace:** [paste relevant logs]
**Audio Sample:** [attach test PCM file if relevant]
```

### 6.2 Feature Request Template

```markdown
**Problem:** [What limitation are you encountering?]
**Proposed Solution:** [How would you solve it?]
**Alternatives Considered:** [Other approaches you thought of]
**Latency Impact:** [Will this affect the ≤50ms budget?]
**Security Impact:** [Any security considerations?]
```
