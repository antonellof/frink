// Tests for the think-level control's parsing and wire mapping.
//
// Both failures this guards are silent. A gear list parsed wrong offers
// a gear the template does not grade (or hides one it does), and a
// kwargs object dropped on the way to the wire makes the control a
// decoration: the model thinks the same whatever is picked.

import assert from "node:assert/strict";
import { test } from "node:test";

import {
  effectiveGear,
  gearTitle,
  parseThinkGears,
  rememberGear,
  thinkToWire,
} from "./think-gears.ts";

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

test("a none gear without an off switch is labelled as the lowest effort", () => {
  const inkling = parseThinkGears(INKLING);
  assert.equal(inkling?.offSwitch, false);
  assert.equal(
    inkling && gearTitle(inkling, "none"),
    "none: lowest effort (model may still think)",
  );
  assert.equal(inkling && gearTitle(inkling, "high"), "high (server default)");
  // A template with a real switch keeps the plain name, and so does
  // an older server that does not say.
  const switched = parseThinkGears({ ...INKLING, thinking_off_switch: true });
  assert.equal(switched && gearTitle(switched, "none"), "none");
  const { thinking_off_switch: _, ...older } = INKLING;
  const unsaid = parseThinkGears(older);
  assert.equal(unsaid?.offSwitch, null);
  assert.equal(unsaid && gearTitle(unsaid, "none"), "none");
});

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

test("the shown gear is the saved one while the model still offers it", () => {
  const gears = parseThinkGears(QWEN3);
  assert.equal(effectiveGear(gears, undefined), "on");
  assert.equal(effectiveGear(gears, "off"), "off");
  // Saved for a graded checkpoint that was swapped out under this id.
  assert.equal(effectiveGear(gears, "high"), "on");
  assert.equal(effectiveGear(null, "off"), null);
});

test("only a non-default gear goes on the wire, as its advertised kwargs", () => {
  const gears = parseThinkGears(QWEN3);
  assert.deepEqual(thinkToWire(gears, "off"), {
    chat_template_kwargs: { enable_thinking: false, thinking_mode: "disabled" },
  });
  // The default is the request with nothing in it.
  assert.deepEqual(thinkToWire(gears, "on"), {});
  assert.deepEqual(thinkToWire(gears, null), {});
  assert.deepEqual(thinkToWire(gears, "high"), {}, "a gear not on offer");
  assert.deepEqual(thinkToWire(null, "off"), {});

  const graded = parseThinkGears(GRADED);
  assert.deepEqual(thinkToWire(graded, "high"), {
    chat_template_kwargs: { enable_thinking: true, reasoning_effort: "high" },
  });
});

test("with no default named, any chosen gear is sent", () => {
  const gears = parseThinkGears({ ...GRADED, default_reasoning_effort: null });
  assert.deepEqual(thinkToWire(gears, "medium"), {
    chat_template_kwargs: { enable_thinking: true, reasoning_effort: "medium" },
  });
});

test("the wire object is a copy, not the parsed table", () => {
  const gears = parseThinkGears(QWEN3);
  const wire = thinkToWire(gears, "off");
  wire.chat_template_kwargs!.enable_thinking = true;
  assert.equal(gears?.kwargs.off.enable_thinking, false);
});

test("picking the default forgets the choice; another gear is kept per model", () => {
  const gears = parseThinkGears(QWEN3)!;
  let saved = rememberGear({}, "qwen", "off", gears);
  assert.deepEqual(saved, { qwen: "off" });
  saved = rememberGear({ ...saved, other: "high" }, "qwen", "on", gears);
  assert.deepEqual(saved, { other: "high" });
  assert.deepEqual(rememberGear({}, "qwen", "bogus", gears), {});
});

/** gpt-oss at the llama.cpp pin lists `none` first (#715). */
const GPT_OSS = {
  id: "gpt-oss",
  supported_reasoning_efforts: ["none", "low", "medium", "high"],
  default_reasoning_effort: "medium",
  reasoning_effort_kwargs: {
    none: { enable_thinking: false, reasoning_effort: "none" },
    low: { reasoning_effort: "low" },
    medium: { reasoning_effort: "medium" },
    high: { reasoning_effort: "high" },
  },
};

test("a none gear is a gear like any other, sent as its kwargs", () => {
  const gears = parseThinkGears(GPT_OSS)!;
  assert.deepEqual(gears.supported, ["none", "low", "medium", "high"]);
  assert.equal(effectiveGear(gears, "none"), "none");
  assert.deepEqual(thinkToWire(gears, "none"), {
    chat_template_kwargs: { enable_thinking: false, reasoning_effort: "none" },
  });
});
