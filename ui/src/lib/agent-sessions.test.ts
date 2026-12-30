import assert from "node:assert/strict";
import { afterEach, beforeEach, test } from "node:test";
import { agentsOffer, answerAsk, offerFrom, openEvents, type AgentsView } from "./agent-sessions.ts";
import { agentSecret, forgetAgentSecret, takeAgentSecret } from "./agent-secret.ts";
import { ApiError, getJson } from "./api.ts";

const SECRET = "ab".repeat(32);
const realFetch = globalThis.fetch;
let sent: { url: string; secret: string | null; redirect?: string; body: unknown }[] = [];

/** A page with the secret, on a server that answers `status` and `body`. */
function page(status: number, body: unknown, base = "", top?: unknown) {
  const session = new Map<string, string>();
  sent = [];
  Object.assign(globalThis, {
    sessionStorage: {
      getItem: (key: string) => session.get(key) ?? null,
      setItem: (key: string, value: string) => void session.set(key, value),
      removeItem: (key: string) => void session.delete(key),
    },
    localStorage: { getItem: (key: string) => (key === "frink.studio.baseUrl" ? base : null) },
    window: {
      top,
      location: { hash: `#agents=${SECRET}`, pathname: "/", search: "", origin: "http://localhost:5173" },
      history: { state: null, replaceState() {} },
    },
    fetch: async (url: string, init: RequestInit) => {
      const headers = new Headers(init.headers);
      sent.push({ url, secret: headers.get("x-frink-agents"), redirect: init.redirect, body: init.body && JSON.parse(String(init.body)) });
      return new Response(JSON.stringify(body), { status });
    },
  });
  takeAgentSecret();
}

const refusal = (type: string) => ({ error: { message: `because ${type}`, type } });

beforeEach(forgetAgentSecret);
afterEach(() => {
  globalThis.fetch = realFetch;
});

test("the secret goes in a header, never in the address", async () => {
  page(200, { id: "s" });
  await answerAsk("s/1", "a", true);
  await openEvents("/admin/agents/sessions/s/events?after=0", new AbortController().signal);
  assert.deepEqual(sent.map((one) => one.secret), [SECRET, SECRET]);
  assert.ok(!sent.some((one) => one.url.includes(SECRET)));
  assert.equal(sent[0].url, "/admin/agents/sessions/s%2F1/answer");
  assert.deepEqual(sent[0].body, { ask: "a", yes: true });
});

test("what carries the secret follows no redirect", async () => {
  page(200, { folders: [] });
  await answerAsk("s", "a", true);
  await openEvents("/admin/agents/sessions/s/events", new AbortController().signal);
  await agentsOffer.look();
  assert.deepEqual(sent.map((one) => [one.secret, one.redirect]), Array(3).fill([SECRET, "error"]));
  sent = [];
  await getJson("/v1/models");
  assert.deepEqual(sent.map((one) => [one.secret, one.redirect]), [[null, "follow"]]);
});

test("inside another page nothing is asked", async () => {
  page(200, {}, "", { another: "window" });
  await assert.rejects(answerAsk("s", "a", true), /tab of its own/);
  await agentsOffer.look();
  assert.equal(agentsOffer.get().state, "locked");
  assert.equal(sent.length, 0);
});

test("a server elsewhere is not even asked", async () => {
  page(200, {}, "https://frink.example");
  await assert.rejects(answerAsk("s", "a", true), /another one/);
  await agentsOffer.look();
  assert.equal(agentsOffer.get().state, "locked");
  assert.equal(sent.length, 0);
});

test("a refused secret is dropped, and no other refusal drops it", async () => {
  page(409, refusal("agents_ask_over"));
  await assert.rejects(answerAsk("s", "a", true));
  assert.equal(agentSecret(), SECRET);
  page(403, refusal("agents_secret"));
  await assert.rejects(answerAsk("s", "a", true), (cause: Error) => !cause.message.includes(SECRET));
  assert.equal(agentSecret(), null);
});

test("what the server offers: off, locked, or on", async () => {
  const failed = (status: number, type?: string) =>
    offerFrom(new ApiError(status, "why", type ? { error: { type } } : null))?.state ?? null;
  assert.equal(failed(404, "agents_off"), "off");
  assert.equal(failed(404), "off");
  assert.equal(failed(403, "agents_secret"), "locked");
  assert.equal(failed(403, "agents_origin"), "locked");
  assert.equal(failed(401), "locked");
  assert.equal(failed(0), null);
  assert.equal(failed(502), null);

  const view: AgentsView = { folders: ["/a"], agents: [], sessions: [], answer_within_ms: 1, page_within_ms: 1 };
  page(200, view);
  await agentsOffer.look();
  page(502, {});
  await agentsOffer.look();
  const offer = agentsOffer.get();
  assert.ok(offer.state === "on" && offer.view.folders[0] === "/a" && offer.trouble, "it stays, with the trouble");
});
