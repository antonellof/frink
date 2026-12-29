import assert from "node:assert/strict";
import { test } from "node:test";
import {
  addCallDeltas,
  callId,
  cutResult,
  parseArgs,
  parseToolsJson,
  readSteps,
  RESULT_CHARS,
  stepsToWire,
  type ToolStep,
} from "./tools.ts";

test("a call is put together from its pieces, and two calls stay two", () => {
  let calls = addCallDeltas([], [
    { index: 0, function: { name: "clock", arguments: "" } },
    { index: 0, function: { arguments: '{"a"' } },
  ]);
  calls = addCallDeltas(calls, [
    { index: 0, function: { arguments: ":1}" } },
    { index: 1, function: { name: "run", arguments: "{}" } },
    { index: 5, function: { name: "lost" } },
  ]);
  assert.deepEqual(calls, [
    { name: "clock", args: '{"a":1}' },
    { name: "run", args: "{}" },
  ]);
});

const step: ToolStep = {
  thought: "hm",
  text: "Let me look.",
  calls: [
    { id: "a", name: "clock", args: "", state: "done", result: "noon" },
    { id: "b", name: "run", args: '{"code":"1"}', state: "waiting" },
  ],
};

test("a round goes back as a turn with its calls, then every result", () => {
  const wire = stepsToWire([step], false);
  assert.deepEqual(wire.map((m) => m.role), ["assistant", "tool", "tool"]);
  assert.equal(wire[0].reasoning_content, undefined);
  assert.equal(wire[0].tool_calls?.[0].function.arguments, "{}", "no arguments are an empty object");
  assert.deepEqual([wire[1].tool_call_id, wire[1].content], ["a", "noon"]);
  assert.match(String(wire[2].content), /stopped before it ran/);
  assert.equal(stepsToWire([step], true)[0].reasoning_content, "hm");
});

test("saved rounds are read back, and what is not one is dropped", () => {
  assert.deepEqual(readSteps({ steps: [step] }), [step]);
  assert.deepEqual(readSteps({ steps: [null, 3, { calls: [] }, { calls: [{ id: "x" }] }] }), []);
  const odd = { calls: [{ id: "x", name: "n", args: "", state: "done", result: { a: 1 } }] };
  assert.deepEqual(readSteps({ steps: [odd] }), []);
  const from = { calls: [{ id: "x", name: "n", args: "", state: "done", from: {} }] };
  assert.deepEqual(readSteps({ steps: [from] }), []);
  assert.deepEqual(readSteps(undefined), []);
});

test("arguments are an object or a reason", () => {
  assert.deepEqual(parseArgs(""), { value: {} });
  assert.deepEqual(parseArgs('{"a":1}'), { value: { a: 1 } });
  assert.ok("error" in parseArgs("[1]"));
  assert.ok("error" in parseArgs("{"));
});

test("own tools are read in both shapes, and refused with a reason", () => {
  const { tools } = parseToolsJson(
    '[{"type":"function","function":{"name":"a","parameters":{"type":"object"}}},{"name":"b","description":"d"}]',
    [],
  );
  assert.deepEqual(tools.map((t) => t.function.name), ["a", "b"]);
  assert.deepEqual(tools[1].function.parameters, { type: "object", properties: {} });
  for (const bad of ["{", "{}", '[{"name":"a b"}]', '[{"name":"a"},{"name":"a"}]', '[{"name":"clock"}]', "[null]"])
    assert.ok(parseToolsJson(bad, ["clock"]).error, bad);
  assert.deepEqual(parseToolsJson(" ", []), { tools: [], error: null });
});

test("a long result says how much was cut, and ids are nine plain characters", () => {
  assert.equal(cutResult("short"), "short");
  assert.match(cutResult("x".repeat(RESULT_CHARS + 7)), /\[cut: 7 more characters\]$/);
  assert.match(callId(), /^[a-z0-9]{9}$/);
  assert.notEqual(callId(), callId());
});
