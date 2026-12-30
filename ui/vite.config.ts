import { fileURLToPath, URL } from "node:url";
import { defineConfig, type ProxyOptions } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { isThisComputer } from "./src/lib/agent-secret.ts";

/** Where a dev server should forward API calls. */
const BACKEND = process.env.FRINK_BACKEND ?? "http://127.0.0.1:8383";

/**
 * Every prefix `frink-server` owns.
 *
 * In dev these are proxied so the browser sees one origin and CORS never
 * enters the picture — no server-side configuration, no preflights, and
 * the `Authorization` header behaves exactly as it will in production.
 * A deployment that serves this app from a different origin instead sets
 * `FRINK_CORS_ORIGINS` on the server to that exact origin (the wildcard
 * is rejected on purpose: `*` plus a bearer token is a credential-leak
 * shape) and points the app at the API with its base-URL setting on the
 * Connect screen.
 */
const API_PREFIXES = ["/v1", "/admin", "/health", "/metrics", "/cache", "/props"];

/** The backend, for every path of its API. */
const proxy: Record<string, ProxyOptions> = Object.fromEntries(
  API_PREFIXES.map((prefix) => [
    prefix,
    {
      target: BACKEND,
      changeOrigin: true,
      // A backend that dies in the middle of a stream: without this the
      // browser is never told and waits for good.
      configure: (server) => {
        server.on("proxyRes", (answer, _request, response) => {
          answer.on("close", () => answer.complete || response.destroy());
        });
        // The secret of the agent sessions is for this computer. The page
        // sees only this proxy, and cannot know that the backend is not.
        if (!isThisComputer(BACKEND))
          server.on("proxyReq", (request) => request.removeHeader("x-frink-agents"));
      },
    },
  ]),
);

/** No other page may show Studio inside itself. A page cannot say this of
 * itself in its HTML, so a static host has to send it too. */
const headers = { "Content-Security-Policy": "frame-ancestors 'none'" };

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: {
      "@": fileURLToPath(new URL("./src", import.meta.url)),
    },
  },
  server: {
    headers,
    proxy,
  },
  preview: {
    headers,
    proxy,
  },
  build: {
    // `ui/dist/` is gitignored: the frontend is a standalone app now, so
    // nothing built here is committed and nothing ships inside the Rust
    // crate. Serve `dist/` with any static file server.
    outDir: "dist",
    target: "es2022",
    sourcemap: false,
    chunkSizeWarningLimit: 900,
  },
});
