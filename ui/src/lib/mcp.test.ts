import assert from "node:assert/strict";
import { test } from "node:test";
import { McpError, mcpClient, readResult, within } from "./mcp.ts";

type Sent = { method?: string; id?: unknown; params?: Record<string, unknown>; result?: unknown; error?: { code: number }; headers: Headers; init: RequestInit };

/** A server that answers each method with what `on` says. */
function server(on: Record<string, (sent: Sent, all: Sent[]) => Response | object>) {
  const all: Sent[] = [];
  const send = (async (_url: string, init: RequestInit) => {
    const sent = { ...JSON.parse(String(init.body)), headers: new Headers(init.headers), init } as Sent;
    all.push(sent);
    if (!sent.method || sent.method.startsWith("notifications/")) return new Response(null, { status: 202 });
    const made =
      on[sent.method]?.(sent, all) ??
      (sent.method === "initialize" ? { protocolVersion: "2025-06-18" } : {});
    if (made instanceof Response) return made;
    return Response.json(
      { jsonrpc: "2.0", id: sent.id, result: made },
      sent.method === "initialize" ? { headers: { "Mcp-Session-Id": `s${all.length}` } } : {},
    );
  }) as unknown as typeof fetch;
  return { all, client: mcpClient("https://tools.test/mcp", { Authorization: "Bearer k" }, send) };
}

const events = (...messages: object[]) =>
  new Response(messages.map((m) => `event: message\r\ndata: ${JSON.stringify(m)}\r\n\r\n`).join(""), {
    headers: { "content-type": "text/event-stream" },
  });

test("a session is opened once, and named with its version from then on", async () => {
  const { all, client } = server({ "tools/list": () => ({ tools: [{ name: "a" }] }) });
  await Promise.all([client.tools(), client.tools()]);
  assert.deepEqual(all.map((m) => m.method), [
    "initialize", "notifications/initialized", "tools/list", "tools/list",
  ]);
  assert.equal(all[0].headers.get("mcp-session-id"), null);
  assert.equal(all[2].headers.get("mcp-session-id"), "s1");
  assert.equal(all[2].headers.get("mcp-protocol-version"), "2025-06-18");
  assert.equal(all[2].headers.get("authorization"), "Bearer k");
  assert.deepEqual([all[2].init.redirect, all[2].init.credentials], ["error", "omit"]);
});

test("a list is read page by page, and one without an end is left", async () => {
  const paged = server({
    "tools/list": ({ params }) =>
      params?.cursor ? { tools: [{ name: "b" }] } : { tools: [{ name: "a", title: 3 }, { x: 1 }], nextCursor: "2" },
  });
  assert.deepEqual((await paged.client.tools()).map((t) => [t.name, t.title]), [["a", undefined], ["b", undefined]]);
  const endless = server({ "tools/list": () => ({ tools: [], nextCursor: "again" }) });
  await endless.client.tools();
  assert.equal(endless.all.filter((m) => m.method === "tools/list").length, 20);
});

test("an answer is found among the events before it, and only a ping is answered", async () => {
  const { all, client } = server({
    "tools/call": ({ id }) =>
      events(
        { method: "notifications/progress", params: {} },
        { id: "p", method: "ping" },
        { id: "q", method: "sampling/createMessage" },
        { id: 999, result: { content: [{ type: "text", text: "not mine" }] } },
        { id, result: { content: [{ type: "text", text: "mine" }] } },
      ),
  });
  assert.deepEqual(await client.call("t", { a: 1 }), { text: "mine", failed: false });
  assert.deepEqual(all.find((m) => m.method === "tools/call")?.params, { name: "t", arguments: { a: 1 } });
  assert.deepEqual(all.find((m) => m.id === "p")?.result, {});
  assert.equal(all.find((m) => m.id === "q")?.error?.code, -32601);
});

test("a forgotten session is opened again, once", async () => {
  let gone = true;
  const { all, client } = server({
    "tools/call": () => {
      if (!gone) return { content: [{ type: "text", text: "ok" }] };
      gone = false;
      return new Response(null, { status: 404 });
    },
  });
  assert.equal((await client.call("t", {})).text, "ok");
  assert.equal(all.filter((m) => m.method === "initialize").length, 2);
  const never = server({ "tools/call": () => new Response(null, { status: 404 }) });
  await assert.rejects(never.client.call("t", {}), /404/);
});

test("a failure says what failed, and opening can be tried again", async () => {
  let closed = true;
  const { client } = server({
    initialize: () => (closed ? new Response(null, { status: 401 }) : { protocolVersion: "2025-03-26" }),
    "tools/call": ({ id }) => Response.json({ id, error: { message: "no such tool" } }),
  });
  await assert.rejects(client.tools(), (e: McpError) => e.status === 401 && /key/.test(e.message));
  closed = false;
  assert.deepEqual(await client.tools(), []);
  await assert.rejects(client.call("t", {}), /no such tool/);
  await assert.rejects(server({ initialize: () => ({ protocolVersion: "1999" }) }).client.tools(), /speaks MCP 1999/);
  await assert.rejects(server({ "tools/list": () => events() }).client.tools(), /without one/);
  const down = mcpClient("https://tools.test", {}, () => Promise.reject(new TypeError("x")));
  await assert.rejects(down.tools(), /CORS/);
});

test("stopping a call tells the server", async () => {
  const stop = new AbortController();
  const { all, client } = server({
    "tools/call": () => {
      stop.abort();
      return new Response(new ReadableStream(), { status: 500 });
    },
  });
  await assert.rejects(client.call("t", {}, { signal: stop.signal }));
  const call = all.find((m) => m.method === "tools/call");
  assert.equal(all.find((m) => m.method === "notifications/cancelled")?.params?.requestId, call?.id);
});

test("a result is text, whatever it is made of", () => {
  const { text, failed } = readResult({
    isError: true,
    content: [
      { type: "text", text: "a" },
      { type: "image", data: "…" },
      { type: "resource", resource: { text: "b" } },
      { type: "resource_link", uri: "file:///c" },
      null,
    ],
  });
  assert.equal(text, "a\n[image: not shown]\nb\nfile:///c\n[unknown: not shown]");
  assert.equal(failed, true);
  assert.equal(readResult({ structuredContent: { n: 1 } }).text, '{"n":1}');
  assert.equal(readResult({}).text, "(no output)");
});

test("a call that takes too long is given up and says so, and a stop is a stop", async () => {
  const slow = (signal: AbortSignal) =>
    new Promise<string>((resolve, reject) => {
      const timer = setTimeout(() => resolve("late"), 200);
      signal.addEventListener("abort", () => {
        clearTimeout(timer);
        reject(signal.reason);
      });
    });
  const never = new AbortController().signal;
  await assert.rejects(within(0.02, never, slow), /did not answer within 0.02 seconds/);
  assert.equal(await within(0, never, slow), "late");
  await assert.rejects(within(0.02, never, async () => Promise.reject(new Error("its own"))), /its own/);
  const stopped = new AbortController();
  const call = within(5, stopped.signal, slow);
  stopped.abort(new Error("stopped"));
  await assert.rejects(call, /stopped/);
});
