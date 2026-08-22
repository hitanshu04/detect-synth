import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  output: "standalone",
  // The dev-only overlay badge sits over the bottom-left of the viewport and
  // lands in the middle of any full-console screenshot. It never ships — it is
  // absent from a production build either way — so switching it off changes
  // nothing about the deployed app and keeps the captures clean.
  devIndicators: false,
};

export default nextConfig;
