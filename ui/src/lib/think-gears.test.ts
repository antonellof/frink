// Tests for the think-level control's parsing and wire mapping.
//
// Both failures this guards are silent. A gear list parsed wrong offers
// a gear the template does not grade (or hides one it does), and a
// kwargs object dropped on the way to the wire makes the control a
// decoration: the model thinks the same whatever is picked.

import assert from "node:assert/strict";
import { test } from "node:test";

import { currentLevel, parseThinkGears, rememberLevel, thinkLevels } from "./think-gears.ts";

/** The entry a real server sends for Qwen3-1.7B. */
const QWEN3 = {
  id: "Qwen3 1.7B Instruct",
  object: "model",
  supported_reasoning_efforts: ["off", "on"],
  default_reasoning_effort: "on",
  reasoning_effort_kwargs: {
    off: { enable_thinking: false, thinking_mode: "disabled" },
    on: { enable_thinking: true, thinking_mode: "enabled" },
  },
};

const GRADED = {
  id: "graded",
  supported_reasoning_efforts: ["off", "low", "medium", "high"],
  default_reasoning_effort: "medium",
  reasoning_effort_kwargs: {
    off: { enable_thinking: false },
    low: { enable_thinking: true, reasoning_effort: "low" },
    medium: { enable_thinking: true, reasoning_effort: "medium" },
    high: { enable_thinking: true, reasoning_effort: "high" },
  },
};

test("the gears are read in the server's order with its default", () => {
  const gears = parseThinkGears(GRADED);
  assert.deepEqual(gears?.supported, ["off", "low", "medium", "high"]);
  assert.equal(gears?.defaultGear, "medium");
  assert.deepEqual(gears?.kwargs.high, {
    enable_thinking: true,
    reasoning_effort: "high",
  });
});

/** The entry the server sends for Inkling 2 (#745): no off switch. */
const INKLING = {
  id: "Inkling-2-Mini",
  supported_reasoning_efforts: ["none", "minimal", "low", "medium", "high", "max"],
  default_reasoning_effort: "high",
  reasoning_effort_kwargs: {
    none: { reasoning_effort: "none" },
    minimal: { reasoning_effort: "minimal" },
    low: { reasoning_effort: "low" },
    medium: { reasoning_effort: "medium" },
    high: { reasoning_effort: "high" },
    max: { reasoning_effort: "max" },
  },
  thinking_off_switch: false,
};

test("a model with no thinking fields has no gears", () => {
  assert.equal(parseThinkGears({ id: "llama", object: "model" }), null);
  assert.equal(parseThinkGears(null), null);
  assert.equal(parseThinkGears("nope"), null);
  // Half the contract is not a gear list.
  assert.equal(
    parseThinkGears({ supported_reasoning_efforts: ["off", "on"] }),
    null,
  );
  assert.equal(
    parseThinkGears({
      supported_reasoning_efforts: [],
      reasoning_effort_kwargs: {},
    }),
    null,
  );
});

test("a gear with nothing to send is dropped, and an empty object is kept", () => {
  const gears = parseThinkGears({
    supported_reasoning_efforts: ["off", 7, "low", "low", "on"],
    default_reasoning_effort: "off",
    reasoning_effort_kwargs: { low: { reasoning_effort: "low" }, on: {} },
  });
  assert.deepEqual(gears?.supported, ["low", "on"]);
  // The advertised default was dropped with its gear, so none is named.
  assert.equal(gears?.defaultGear, null);
  assert.deepEqual(gears?.kwargs.on, {});
});

test("a default outside the list is not a default", () => {
  const gears = parseThinkGears({ ...QWEN3, default_reasoning_effort: "high" });
  assert.equal(gears?.defaultGear, null);
  const absent = parseThinkGears({ ...QWEN3, default_reasoning_effort: undefined });
  assert.equal(absent?.defaultGear, null);
});

const ids = (entry: object) => thinkLevels(parseThinkGears(entry)!).map((level) => level.id);

test("a template that only knows on has levels by budget", () => {
  assert.deepEqual(ids(QWEN3), ["default", "off", "low", "medium", "high", "max"]);
  const level = (id: string) => currentLevel(parseThinkGears(QWEN3), id)!;
  assert.deepEqual(level("off").wire, {
    chat_template_kwargs: { enable_thinking: false, thinking_mode: "disabled" },
  });
  assert.equal(level("medium").note, "Max 2,048 tokens");
  assert.deepEqual(level("medium").wire, {
    chat_template_kwargs: { enable_thinking: true, thinking_mode: "enabled" },
    reasoning_budget_tokens: 2048,
  });
  assert.equal(level("max").wire.reasoning_budget_tokens, -1);
});

test("a template that grades effort keeps its own levels, with no budget", () => {
  assert.deepEqual(ids(GRADED), ["default", "off", "low", "medium", "high"]);
  assert.deepEqual(currentLevel(parseThinkGears(GRADED), "high")?.wire, {
    chat_template_kwargs: { enable_thinking: true, reasoning_effort: "high" },
  });
  assert.equal(currentLevel(parseThinkGears(GRADED), "default")?.note, "Medium");
});

test("a model that always thinks can still be given a budget", () => {
  const always = { supported_reasoning_efforts: ["on"], reasoning_effort_kwargs: { on: {} } };
  assert.deepEqual(currentLevel(parseThinkGears(always), "low")?.wire, {
    reasoning_budget_tokens: 512,
  });
});

test("the default says nothing on the wire, and so does a level not on offer", () => {
  const gears = parseThinkGears(QWEN3);
  assert.deepEqual(currentLevel(gears, undefined)?.wire, {});
  assert.equal(currentLevel(gears, "minimal")?.id, "default");
  assert.equal(currentLevel(gears, "on")?.id, "max", "saved before there were budgets");
  assert.equal(currentLevel(null, "off"), null);
});

test("a none that still thinks says so", () => {
  const none = (entry: object) => currentLevel(parseThinkGears(entry), "none")?.note;
  assert.equal(none(INKLING), "May still think");
  assert.equal(none({ ...INKLING, thinking_off_switch: true }), undefined);
});

test("the wire object is a copy, not the parsed table", () => {
  const gears = parseThinkGears(QWEN3)!;
  currentLevel(gears, "off")!.wire.chat_template_kwargs!.enable_thinking = true;
  assert.equal(gears.kwargs.off.enable_thinking, false);
});

test("a level is kept per model, and the default is not kept", () => {
  assert.deepEqual(rememberLevel({ other: "high" }, "qwen", "off"), { other: "high", qwen: "off" });
  assert.deepEqual(rememberLevel({ other: "high", qwen: "off" }, "qwen", "default"), { other: "high" });
});
