import assert from "node:assert/strict";
import { beforeEach, test } from "node:test";
import { agentSecret, forgetAgentSecret, isThisComputer, takeAgentSecret } from "./agent-secret.ts";

const SECRET = "0123456789abcdef".repeat(4);

/** A tab at `hash`, with what a page can leave behind in it. */
function tab(hash: string, top?: unknown) {
  const session = new Map<string, string>();
  const local = new Map<string, string>();
  const storage = (map: Map<string, string>) => ({
    getItem: (key: string) => map.get(key) ?? null,
    setItem: (key: string, value: string) => void map.set(key, value),
    removeItem: (key: string) => void map.delete(key),
  });
  const addresses: string[] = [];
  Object.assign(globalThis, {
    sessionStorage: storage(session),
    localStorage: storage(local),
    window: {
      top,
      location: { hash, pathname: "/ui/sessions", search: "?a=1" },
      history: { state: { idx: 3 }, replaceState: (state: unknown, _: string, to: string) => {
        assert.deepEqual(state, { idx: 3 }, "the router's own state stays");
        addresses.push(to);
      } },
    },
  });
  return { session, local, addresses };
}

beforeEach(() => {
  tab("");
  forgetAgentSecret();
});

test("the secret leaves the address and stays in the tab alone", () => {
  const { session, local, addresses } = tab(`#agents=${SECRET}`);
  assert.equal(takeAgentSecret(), true);
  assert.deepEqual(addresses, ["/ui/sessions?a=1"]);
  assert.equal(agentSecret(), SECRET);
  assert.deepEqual([...session.values()], [SECRET]);
  assert.equal(local.size, 0);
  forgetAgentSecret();
  assert.equal(agentSecret(), null);
  assert.equal(session.size, 0);
});

test("inside another page there is no secret", () => {
  tab(`#agents=${SECRET}`);
  takeAgentSecret();
  // The same tab, and its storage, which a frame in it shares.
  const { session, addresses } = tab(`#agents=${SECRET}`, { another: "window" });
  session.set("frink.studio.agents", SECRET);
  assert.equal(agentSecret(), null);
  assert.equal(takeAgentSecret(), false);
  assert.equal(addresses.length, 1, "and it is out of the address");
  assert.equal(agentSecret(), null);
});

test("what cannot be a secret is taken out of the address and not kept", () => {
  for (const bad of ["", "abc", `${SECRET}\n`, `${SECRET}&x=1`, "é".repeat(64)]) {
    const { session, addresses } = tab(`#agents=${bad}`);
    assert.equal(takeAgentSecret(), false, bad);
    assert.equal(addresses.length, 1, "and out of the address");
    assert.equal(agentSecret(), null);
    assert.equal(session.size, 0);
  }
  const { addresses } = tab("#settings/general");
  assert.equal(takeAgentSecret(), false);
  assert.equal(addresses.length, 0, "another fragment is not ours");
});

test("only this computer is sent it", () => {
  for (const here of ["http://localhost:5173", "http://127.0.0.1:8383", "http://127.1.2.3", "http://[::1]:80"])
    assert.ok(isThisComputer(here), here);
  for (const elsewhere of [
    "https://studio.example",
    "http://localhost.evil.example:5173",
    "http://localhost@evil.example",
    "http://127.0.0.1.evil.example",
    "http://192.168.1.2:5173",
    "file:///tmp/x",
    "null",
    "",
  ])
    assert.ok(!isThisComputer(elsewhere), elsewhere);
});
