import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { AGENTS, quoted, startCommands, STARTERS } from "./agents.ts";

const target = { base: "http://127.0.0.1:8383", model: "m-7B", key: "", context: 32768 };
const setup = (id: string, more = {}) => AGENTS.find((a) => a.id === id)!.setup({ ...target, ...more });

test("every agent is told the address, and the model where it takes one", () => {
  for (const agent of AGENTS) {
    const text = agent.setup(target);
    assert.ok(text.includes(target.base), agent.id);
    if (agent.id !== "environment") assert.ok(text.includes("m-7B"), agent.id);
  }
});

test("a key is passed on, and its absence is said as each tool needs it", () => {
  assert.match(setup("claude-code"), /AUTH_TOKEN=none/);
  assert.match(setup("claude-code", { key: "k1" }), /AUTH_TOKEN=k1/);
  assert.equal(JSON.parse(setup("opencode")).provider.frink.options.apiKey, undefined);
  assert.equal(JSON.parse(setup("opencode", { key: "k1" })).provider.frink.options.apiKey, "k1");
  assert.doesNotMatch(setup("codex"), /env_key/);
  assert.match(setup("codex", { key: "k1" }), /env_key = "FRINK_API_KEY"/);
  assert.doesNotMatch(setup("codex", { key: "k1" }), /k1/, "the file names the variable");
});

test("a context nobody knows is left out", () => {
  assert.match(setup("claude-code"), /CONTEXT_TOKENS=32768/);
  assert.doesNotMatch(setup("claude-code", { context: null }), /CONTEXT_TOKENS/);
});

test("a value cannot leave its place in a command or a file", () => {
  assert.equal(quoted("a b'; rm x"), `'a b'\\''; rm x'`);
  assert.match(setup("claude-code", { model: "a$(x)" }), /MODEL='a\$\(x\)'/);
  assert.match(setup("codex", { model: 'a"b' }), /model = "a\\"b"/);
});

test("the start commands name the server's port, unless it is the usual one", () => {
  const commands = (base: string) => startCommands(base).map((c) => c.command);
  assert.deepEqual(commands("http://127.0.0.1:8383"), [
    "frink start claude",
    "frink start pi",
    "frink start opencode",
    "frink start codex",
  ]);
  assert.equal(commands("http://localhost:8401/")[0], "frink start claude --port 8401");
});

test("a server the command cannot join has no start commands", () => {
  for (const base of ["http://192.168.1.4:8383", "https://127.0.0.1:8383", "", "nonsense"]) {
    assert.deepEqual(startCommands(base), [], base);
  }
});

test("the agents offered are the ones the command knows", () => {
  const table = readFileSync(
    new URL("../../../crates/frink-server/src/agents/mod.rs", import.meta.url),
    "utf8",
  );
  const known = [...table.matchAll(/^ {8}id: "(\w+)",$/gm)].map((m) => m[1]);
  assert.deepEqual(STARTERS.map((s) => s.id), known);
});
