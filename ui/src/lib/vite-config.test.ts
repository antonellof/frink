import assert from "node:assert/strict";
import { createServer as createBackend } from "node:http";
import type { AddressInfo } from "node:net";
import { fileURLToPath } from "node:url";
import { test } from "node:test";
import { createServer, loadConfigFromFile } from "vite";

const FILE = fileURLToPath(new URL("../../vite.config.ts", import.meta.url));

/** What Studio's own server passes on to a backend at `host`. */
async function through(host: string) {
  const heard: (string | string[] | undefined)[] = [];
  const backend = createBackend((request, response) => {
    heard.push(request.headers["x-frink-agents"], request.headers["x-other"]);
    response.end("{}");
  });
  await new Promise<void>((done) => backend.listen(0, "0.0.0.0", done));
  process.env.FRINK_BACKEND = `http://${host}:${(backend.address() as AddressInfo).port}`;
  const loaded = await loadConfigFromFile({ command: "serve", mode: "development" }, FILE);
  const config = loaded!.config;
  const studio = await createServer({
    configFile: false,
    logLevel: "error",
    optimizeDeps: { noDiscovery: true },
    server: { ...config.server, host: "127.0.0.1", port: 0, ws: false },
  });
  try {
    await studio.listen();
    const at = `http://127.0.0.1:${(studio.httpServer!.address() as AddressInfo).port}`;
    await fetch(`${at}/admin/agents/sessions`, { headers: { "x-frink-agents": "ab", "x-other": "1" } });
    const page = await fetch(`${at}/ui/sessions`, { headers: { accept: "text/html" } });
    return { heard, config, csp: page.headers.get("content-security-policy") };
  } finally {
    delete process.env.FRINK_BACKEND;
    await studio.close();
    backend.close();
  }
}

test("the proxy passes the secret on to this computer alone", async () => {
  assert.deepEqual((await through("127.0.0.1")).heard, ["ab", "1"]);
  // Reaches the same backend, by an address that is not this computer's own.
  assert.deepEqual((await through("0.0.0.0")).heard, [undefined, "1"]);
});

test("no other page may frame Studio", async () => {
  const { csp, config } = await through("127.0.0.1");
  assert.equal(csp, "frame-ancestors 'none'");
  assert.deepEqual(config.preview?.headers, config.server?.headers);
});
