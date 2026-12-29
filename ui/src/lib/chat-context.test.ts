import assert from "node:assert/strict";
import { test } from "node:test";
import { contextTokens, nearlyFull, recordedSystem } from "./chat-context.ts";
import { commandsFor } from "./commands.ts";

const answer = (custom: Record<string, unknown>) => ({ role: "assistant", metadata: { custom } });
const measured = (prompt_tokens: number, completion_tokens?: number) =>
  answer({ stats: { usage: { prompt_tokens, completion_tokens } } });

test("the context holds the last measured prompt and its answer", () => {
  assert.equal(contextTokens([]), null);
  assert.equal(contextTokens([measured(10, 5), measured(40, 2)]), 42);
  // Stopped, so never measured: the one before still says how full it is.
  assert.equal(contextTokens([measured(10, 5), answer({}), { role: "user" }]), 15);
  assert.equal(contextTokens([measured(10)]), 10);
  // A summary was written from what it replaced.
  const summary = answer({ compacted: 0, stats: { usage: { prompt_tokens: 90 } } });
  assert.equal(contextTokens([measured(80, 5), summary]), null);
  assert.equal(contextTokens([measured(80, 5), summary, measured(20, 1)]), 21);
});

test("a chat is nearly full at four fifths, and never where that is unknown", () => {
  assert.deepEqual([nearlyFull(799, 1000), nearlyFull(800, 1000)], [false, true]);
  assert.deepEqual([nearlyFull(null, 1000), nearlyFull(800, null), nearlyFull(800, 0)], [false, false, false]);
});

test("the last answer that recorded a system prompt decides, empty included", () => {
  assert.equal(recordedSystem([answer({}), { role: "user", metadata: { custom: { system: "no" } } }]), null);
  assert.equal(recordedSystem([answer({ system: "a" }), answer({})]), "a");
  assert.equal(recordedSystem([answer({ system: "a" }), answer({ system: "" })]), "");
});

test("a slash offers the commands it is the start of, and no message is one", () => {
  const names = (text: string) => commandsFor(text).map((command) => command.name);
  assert.equal(names("/").length, 6);
  assert.deepEqual(names("/S"), ["settings", "system"]);
  assert.deepEqual(names("/image"), ["image"]);
  for (const text of ["", "a /", "/image a tree", "/etc/hosts", "/x"]) assert.deepEqual(names(text), []);
});
