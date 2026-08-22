# ═══════════════════════════════════════════════════════════════════
# DetectSynth — Frontend Dockerfile (Next.js)
# ═══════════════════════════════════════════════════════════════════

# Stage 1: Dependencies
FROM node:20-alpine AS deps
WORKDIR /app
COPY package.json package-lock.json* ./
RUN npm ci

# Stage 2: Build
FROM node:20-alpine AS builder
WORKDIR /app
COPY --from=deps /app/node_modules ./node_modules
COPY . .

# NEXT_PUBLIC_* are inlined into the client bundle at BUILD time, so they must
# arrive as build args — a runtime `environment:` entry can never reach the
# browser bundle (D8.1, defect 7). Defaults keep a bare `docker build` working.
ARG NEXT_PUBLIC_WS_URL=ws://localhost:8000/ws/v1/firewall
ARG NEXT_PUBLIC_API_URL=http://localhost:8000
ENV NEXT_PUBLIC_WS_URL=$NEXT_PUBLIC_WS_URL
ENV NEXT_PUBLIC_API_URL=$NEXT_PUBLIC_API_URL

# Disable telemetry during build
ENV NEXT_TELEMETRY_DISABLED 1
# Tells next.config.ts to emit the standalone server this Dockerfile's
# runner stage depends on. Unset on Vercel, whose own build pipeline needs
# the opposite (ordinary) output shape — see next.config.ts.
ENV DOCKER_BUILD=1
RUN npm run build

# Stage 3: Production Runner
FROM node:20-alpine AS runner
WORKDIR /app

ENV NODE_ENV production
ENV NEXT_TELEMETRY_DISABLED 1

# Create non-root user
RUN addgroup --system --gid 1001 nodejs
RUN adduser --system --uid 1001 nextjs

# Copy built assets
COPY --from=builder /app/public ./public
COPY --from=builder --chown=nextjs:nodejs /app/.next/standalone ./
COPY --from=builder --chown=nextjs:nodejs /app/.next/static ./.next/static

USER nextjs

EXPOSE 3000

ENV PORT 3000
ENV HOSTNAME "0.0.0.0"

# Run the Next.js standalone server
CMD ["node", "server.js"]
