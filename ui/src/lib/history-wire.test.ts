// Which turns the Studio replays to the server.
//
// What is worth pinning: an assistant turn cut off inside its thought
// still goes back (empty), so the history keeps alternating, and its
// thought does not; a failed turn does not go back at all.

import assert from "node:assert/strict";
import { test } from "node:test";

import { historyToWire } from "./history-wire.ts";

test("a turn cut off mid-thought is replayed empty, keeping alternation", () => {
  const wire = historyToWire([
    { role: "user", text: "first", failed: false },
    { role: "assistant", text: "", failed: false },
    { role: "user", text: "second", failed: false },
  ]);
  assert.deepEqual(wire, [
    { role: "user", content: "first" },
    { role: "assistant", content: "" },
    { role: "user", content: "second" },
  ]);
});

test("a failed turn and a non-chat role are not replayed", () => {
  const wire = historyToWire([
    { role: "user", text: "q", failed: false },
    { role: "assistant", text: "partial", failed: true },
    { role: "system", text: "s", failed: false },
    { role: "user", text: "", failed: false },
    { role: "assistant", text: "a", failed: false },
  ]);
  assert.deepEqual(wire, [
    { role: "user", content: "q" },
    { role: "assistant", content: "a" },
  ]);
});

test("a thought goes back only with the assistant turn that carries one", () => {
  const wire = historyToWire([
    { role: "user", text: "q", failed: false, thought: "no" },
    { role: "assistant", text: "a", failed: false, thought: "because" },
    { role: "assistant", text: "b", failed: false },
  ]);
  assert.deepEqual(wire, [
    { role: "user", content: "q" },
    { role: "assistant", content: "a", reasoning_content: "because" },
    { role: "assistant", content: "b" },
  ]);
});

test("the calls of an earlier answer go back above it", () => {
  const steps = [
    { thought: "t", text: "", calls: [{ id: "a", name: "clock", args: "{}", state: "done" as const, result: "noon" }] },
  ];
  const turns = [
    { role: "user", text: "time?", failed: false },
    { role: "assistant", text: "Noon.", failed: false, steps },
  ];
  const wire = historyToWire(turns);
  assert.deepEqual(wire.map((m) => m.role), ["user", "assistant", "tool", "assistant"]);
  assert.equal(wire[1].reasoning_content, undefined, "an old thought is not sent unasked");
  assert.equal(wire[2].content, "noon");
});
