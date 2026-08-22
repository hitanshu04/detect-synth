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
# Ensure the weights directory exists
RUN mkdir -p /app/weights

# Change ownership to non-root user
RUN chown -R detectsynth:detectsynth /app

USER detectsynth

# Expose FastAPI WebSocket port
EXPOSE 8000

# Run the WebSocket server
CMD ["python", "-m", "backend.main"]
