# ═══════════════════════════════════════════════════════════════════
# DetectSynth — Backend Dockerfile
# ═══════════════════════════════════════════════════════════════════

# Stage 1: Build dependencies
FROM python:3.10-slim AS builder

WORKDIR /app
COPY requirements.txt .

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends gcc build-essential

# Install dependencies into a local directory
RUN pip install --user --no-cache-dir -r requirements.txt

# Stage 2: Final lightweight image
FROM python:3.10-slim

# Create a non-root user for security (40 LPA+ best practice)
RUN useradd -m -s /bin/bash detectsynth

WORKDIR /app

# Copy installed Python packages from builder
COPY --from=builder /root/.local /home/detectsynth/.local
ENV PATH=/home/detectsynth/.local/bin:$PATH

# Copy backend source code
COPY backend/ ./backend/
# Copy model weights INTO the image. docker-compose mounts weights/ as a
# read-only volume locally (host bind mounts don't exist off a developer's
# machine), so a platform without that mount — Hugging Face Spaces — needs
# the two checkpoints baked in. requirements.txt/backend/weights are all
# that FUSION_CHECKPOINTS needs to start; nothing else in weights/ ships.
COPY weights/detect_synth.d42.pth weights/detect_synth.d42.pth.meta.json ./weights/
COPY weights/detect_synth.d62.pth weights/detect_synth.d62.pth.meta.json ./weights/

# matplotlib (backend/model.py, Grad-CAM colormap) writes a font cache on
# first import, normally to $HOME. MPLCONFIGDIR overrides that directly and
# is the mechanism matplotlib itself provides for this — NOT changing $HOME,
# which pip's --user site-packages resolution also depends on at runtime.
# Learned the hard way: an earlier version of this Dockerfile set ENV
# HOME=/tmp for the same matplotlib reason, and broke `import numpy` on
# every request — pip installed packages to /home/detectsynth/.local in the
# builder stage, and Python's user-site lookup recomputes that path from
# $HOME, so redirecting HOME silently pointed it at an empty /tmp/.local.
# Caught by a local `docker run` smoke test before this ever reached a
# real deployment.
ENV MPLCONFIGDIR=/tmp/mplconfig

# Change ownership to non-root user
RUN chown -R detectsynth:detectsynth /app

USER detectsynth

# Cache Silero VAD in the image at build time, not fetched at container
# startup. load_vad_model() calls torch.hub.load(..., force_reload=False),
# which downloads a GitHub zipball on first run and then reuses whatever it
# finds in $HOME/.cache/torch/hub — this RUN populates that cache during the
# build (network is fine here; build machines are not egress-constrained the
# way some free-tier PaaS containers are), so nothing downloads at runtime.
# Measured: 18s locally, but on one platform's free tier this same download
# never completed within that platform's own port-scan timeout — the process
# was alive, just still waiting on the network, and got killed for never
# opening a port. No code change: force_reload=False means this is the exact
# same call load_vad_model() already makes; it now always finds a hit.
RUN python -c "import torch; torch.hub.load(repo_or_dir='snakers4/silero-vad', model='silero_vad', trust_repo=True)"

# Expose FastAPI WebSocket port
EXPOSE 8000

# Run the WebSocket server
CMD ["python", "-m", "backend.main"]
