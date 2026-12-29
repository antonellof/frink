import assert from "node:assert/strict";
import { test } from "node:test";
import { parseChoice, withTool } from "./tool-choice.ts";

test("nothing is offered or allowed until someone says so", () => {
  for (const value of [null, "x", { on: "all", always: true }, { always: [1, null] }])
    assert.deepEqual(parseChoice(value), { on: [], always: [] });
});

test("offering a tool does not allow it", () => {
  const on = withTool(parseChoice(null), "on", "run_python", true);
  assert.deepEqual(on, { on: ["run_python"], always: [] });
  assert.deepEqual(withTool(on, "on", "run_python", true), on);
  assert.deepEqual(withTool(on, "on", "run_python", false).on, []);
});
