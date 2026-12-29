import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import vm from "node:vm";

const SOURCE = readFileSync(new URL("../../public/sw.js", import.meta.url), "utf8");
const HOST = "http://studio.test";

/** The worker with a cache and a network the test controls. */
function worker() {
  const kept = new Map<string, Response>();
  const site = new Map<string, Response | null>();
  const asked: string[] = [];
  const keyOf = (key: string | { url: string }) =>
    typeof key === "string" ? key : new URL(key.url).pathname;
  const cache = {
    match: async (key: string | { url: string }) => kept.get(keyOf(key))?.clone(),
    put: async (key: string | { url: string }, value: Response) => void kept.set(keyOf(key), value),
    keys: async () => [...kept.keys()],
    delete: async (key: string) => kept.delete(key),
  };
  const handlers: Record<string, (event: unknown) => void> = {};
  vm.runInNewContext(SOURCE, {
    URL,
    caches: { open: async () => cache },
    fetch: async (request: { url: string }) => {
      const path = keyOf(request);
      asked.push(path);
      const answer = site.get(path);
      if (!answer) throw new TypeError("offline");
      return answer.clone();
    },
    self: {
      location: { origin: HOST },
      addEventListener: (name: string, run: (event: unknown) => void) => (handlers[name] = run),
    },
  });
  const get = async (path: string, mode = "cors", method = "GET") => {
    let answer: Promise<Response> | null = null;
    handlers.fetch({
      request: { url: new URL(path, HOST).href, mode, method },
      respondWith: (given: Promise<Response>) => (answer = given),
    });
    return answer ? await ((await answer) as Response).text() : null;
  };
  const publish = (path: string, body: string, type = "text/javascript", status = 200) =>
    site.set(path, new Response(body, { status, headers: { "content-type": type } }));
  return { get, publish, asked, kept, offline: () => site.clear() };
}

test("nothing but the page and its built files is touched", async () => {
  const { get } = worker();
  for (const path of ["/v1/models", "/health", "/favicon.svg", "http://other.test/assets/a.js"])
    assert.equal(await get(path), null);
  assert.equal(await get("/v1/conversations", "navigate"), null);
  assert.equal(await get("/uix", "navigate"), null);
  assert.equal(await get("/assets/a.js", "cors", "POST"), null);
});

test("the app opens while its host is away", async () => {
  const { get, publish, offline } = worker();
  publish("/ui/chat", "page 1", "text/html");
  publish("/assets/a.js", "a");
  assert.equal(await get("/ui/chat", "navigate"), "page 1");
  await get("/assets/a.js");
  offline();
  assert.equal(await get("/ui/models", "navigate"), "page 1");
  assert.equal(await get("/assets/a.js"), "a");
  await assert.rejects(get("/assets/b.js"), /offline/);
});

test("a new version is taken at once, and the old one's files go", async () => {
  const { get, publish, kept, asked } = worker();
  publish("/ui/chat", "page 1", "text/html");
  publish("/assets/a.js", "a");
  await get("/ui/chat", "navigate");
  await get("/assets/a.js");
  await get("/assets/a.js");
  await get("/ui/chat", "navigate");
  assert.equal(asked.filter((path) => path === "/assets/a.js").length, 1);
  assert.equal(kept.size, 2);
  publish("/ui/chat", "page 2", "text/html");
  assert.equal(await get("/ui/chat", "navigate"), "page 2");
  assert.deepEqual([...kept.keys()], ["/index.html"]);
});

test("an error or a stand-in page is shown and not kept", async () => {
  const { get, publish, kept } = worker();
  publish("/ui/chat", "bad gateway", "text/html", 502);
  assert.equal(await get("/ui/chat", "navigate"), "bad gateway");
  publish("/assets/gone.js", "<html>", "text/html");
  assert.equal(await get("/assets/gone.js"), "<html>");
  publish("/assets/err.js", "no", "text/plain", 500);
  await get("/assets/err.js");
  assert.equal(kept.size, 0);
});
