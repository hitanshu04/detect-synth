import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // "standalone" packages a self-contained server.js + minimal node_modules —
  // exactly what frontend/Dockerfile's runner stage copies and runs for local
  // docker-compose. Vercel's OWN build pipeline does the equivalent packaging
  // itself and expects the ordinary (non-standalone) output shape to do it;
  // standalone mode doesn't produce the file-trace manifest Vercel's
  // onBuildComplete hook reads, and the build fails there with an ENOENT for
  // .next/next-server.js.nft.json. DOCKER_BUILD is set only inside the
  // Dockerfile (never on Vercel), so each target gets the shape it needs.
  output: process.env.DOCKER_BUILD ? "standalone" : undefined,
  // The dev-only overlay badge sits over the bottom-left of the viewport and
  // lands in the middle of any full-console screenshot. It never ships — it is
  // absent from a production build either way — so switching it off changes
  // nothing about the deployed app and keeps the captures clean.
  devIndicators: false,
};

export default nextConfig;
