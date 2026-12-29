import assert from "node:assert/strict";
import { test } from "node:test";
import { fillTemplate, McpError, mcpClient, readFilled, readResult, templateNames, within } from "./mcp.ts";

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

const LISTS = {
  "tools/list": () => ({ tools: [{ name: "t" }] }),
  "prompts/list": () => ({ prompts: [{ name: "p", arguments: [{ name: "a", required: true }, { name: "b" }, {}] }, {}] }),
  "resources/list": () => ({ resources: [{ uri: "r:1", name: "one" }, { name: "no address" }, { uri: "r:2" }] }),
  "resources/templates/list": () => ({
    resourceTemplates: [{ uriTemplate: "r:{id}", name: "by id" }, { uriTemplate: "r:{?q*}", name: "odd" }],
  }),
};
const hello = (capabilities: object) => () => ({ protocolVersion: "2025-06-18", capabilities });

test("prompts and resources are asked only of a server that says it has them", async () => {
  const without = server({ ...LISTS, initialize: hello({ tools: {} }) });
  assert.deepEqual([await without.client.prompts(), await without.client.resources()], [[], []]);
  assert.deepEqual(without.all.map((m) => m.method), ["initialize", "notifications/initialized"]);

  const all = server({ ...LISTS, initialize: hello({ prompts: {}, resources: {} }) });
  assert.deepEqual((await all.client.prompts()).map((p) => [p.name, p.arguments.map((a) => [a.name, a.required])]), [
    ["p", [["a", true], ["b", false]]],
  ]);
  // A template Studio cannot fill in is not offered.
  assert.deepEqual((await all.client.resources()).map((r) => [r.uri, r.name]), [["r:1", "one"], ["r:2", "r:2"], ["r:{id}", "by id"]]);
  assert.deepEqual(await all.client.tools(), []);
});

test("resources are listed for a server without templates", async () => {
  const { client } = server({
    ...LISTS,
    initialize: hello({ resources: {} }),
    "resources/templates/list": ({ id }) => Response.json({ id, error: { message: "Method not found" } }),
  });
  assert.equal((await client.resources()).length, 2);
});

test("a template is filled in with what an address can hold", () => {
  assert.deepEqual(templateNames("file:///{+path}/{id}/{id}"), ["path", "id"]);
  assert.equal(templateNames("x{?a,b}"), null);
  assert.equal(fillTemplate("file:///{+path}?v={id}", { path: "a b/c", id: "1&2/3" }), "file:///a%20b/c?v=1%262%2F3");
});

test("a filled prompt is one text, with its files beside it", async () => {
  const { client, all } = server({
    "prompts/get": () => ({
      messages: [
        { role: "user", content: { type: "text", text: "look" } },
        { role: "user", content: { type: "image", mimeType: "image/png", data: "aGk=" } },
        { role: "user", content: [{ type: "resource", resource: { uri: "f:a", text: "A" } }, { type: "audio" }] },
      ],
    }),
    "resources/read": () => ({ contents: [{ uri: "f:b", text: "B", mimeType: "text/plain" }, { uri: "f:c" }, null] }),
  });
  assert.deepEqual(await client.prompt("p", { a: "1" }), {
    text: "look\n\n[audio: not shown]",
    contents: [
      { uri: "image", mimeType: "image/png", blob: "aGk=" },
      { uri: "f:a", mimeType: "", text: "A" },
    ],
  });
  assert.deepEqual(all.find((m) => m.method === "prompts/get")?.params, { name: "p", arguments: { a: "1" } });
  assert.deepEqual(await client.read("f:b"), [{ uri: "f:b", mimeType: "text/plain", text: "B" }]);
  const say = (role: string, text: string) => ({ role, content: { type: "text", text } });
  assert.equal(readFilled({ messages: [say("user", "a"), say("assistant", "b")] }).text, "User: a\n\nAssistant: b");
});
