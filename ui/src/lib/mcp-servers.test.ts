import assert from "node:assert/strict";
import { test } from "node:test";
import { addServer, changeServer, connect, inTheClear, mcp, mcpUrl, offers, parseServers, toolKey, wireName } from "./mcp-servers.ts";

test("an address is http or https, with no password in it", () => {
  assert.equal(mcpUrl(" https://a.test/mcp#x "), "https://a.test/mcp");
  for (const bad of ["", "a.test", "file:///a", "javascript:1", "https://me:pw@a.test"]) assert.equal(mcpUrl(bad), null, bad);
});

test("a key over plain http is only quiet on this computer", () => {
  assert.equal(inTheClear("http://a.test/"), true);
  assert.equal(inTheClear("http://127.0.0.1.a.test/"), true);
  for (const safe of ["https://a.test/", "http://localhost:3000/", "http://127.0.0.1/", "http://[::1]:1/"])
    assert.equal(inTheClear(safe), false, safe);
});

test("saved servers are read back, and what is not one is dropped", () => {
  const good = { id: "1", name: "A", url: "https://a.test/", key: "k", on: true, off: ["x"] };
  assert.deepEqual(parseServers([good, good, null, { id: "2" }, { url: "https://b.test" }]), [good]);
  assert.deepEqual(parseServers([{ id: "3", url: "https://b.test/x", on: "yes", off: [1] }]), [
    { id: "3", name: "b.test", url: "https://b.test/x", key: "", on: false, off: [] },
  ]);
  assert.deepEqual(parseServers("x"), []);
});

test("two servers with one tool name get two names, and separate permission", () => {
  const taken = new Set(["search"]);
  assert.equal(wireName("find", "My docs", taken), "find");
  assert.equal(wireName("search", "My docs", taken), "My_docs_search");
  assert.equal(wireName("search", "My docs", new Set([...taken, "My_docs_search"])), "My_docs_search_2");
  assert.equal(wireName("a.b/c", "s", taken), "a_b_c");
  assert.equal(wireName("é", "s", taken), "tool");
  for (const name of [wireName("x".repeat(99), "s", taken), wireName("x".repeat(64), "s".repeat(99), new Set(["x".repeat(64)]))])
    assert.match(name, /^[a-zA-Z0-9_-]{1,64}$/);
  assert.notEqual(toolKey({ url: "https://a.test/" }, "t"), toolKey({ url: "https://b.test/" }, "t"));
});

test("what a server offers comes after its tools, and goes when it is turned off", async () => {
  const real = globalThis.fetch;
  globalThis.fetch = (async (url: string, init: RequestInit) => {
    const { id, method } = JSON.parse(String(init.body)) as { id?: number; method: string };
    const isBad = url.includes("bad");
    const result = {
      initialize: { protocolVersion: "2025-06-18", capabilities: { tools: {}, prompts: {} } },
      "tools/list": { tools: [{ name: "t" }] },
      "prompts/list": { prompts: [{ name: "p" }] },
    }[method];
    if (method === "prompts/list" && isBad) return Response.json({ id, error: { message: "broken" } });
    return Response.json({ id, result });
  }) as typeof fetch;
  try {
    addServer({ name: "Good", url: "https://good.test/", key: "" });
    addServer({ name: "Bad", url: "https://bad.test/", key: "" });
    const ids = mcp().servers.map((s) => s.id);
    await Promise.all(ids.map(connect));
    // Its tools work all the same.
    assert.deepEqual(ids.map((id) => mcp().status.get(id)?.state), ["ready", "ready"]);
    const told = () => offers(mcp(), "prompts").map((o) => [o.server.name, o.listed.items.length, o.listed.error]);
    assert.deepEqual(told(), [["Good", 1, undefined], ["Bad", 0, "broken"]]);
    assert.deepEqual(offers(mcp(), "resources"), []);
    changeServer(ids[0], { on: false });
    assert.deepEqual(told(), [["Bad", 0, "broken"]]);
  } finally {
    globalThis.fetch = real;
  }
});
