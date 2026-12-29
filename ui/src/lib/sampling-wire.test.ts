// Tests for the panel-to-request mapping.
//
// The failure these guard is silent on both sides: a `0` sent for an
// empty budget box makes every thought end the moment it opens, and a
// budget dropped on the way to the wire makes the box a decoration.
// Neither is an error anywhere.

import assert from "node:assert/strict";
import { test } from "node:test";

import { parseReasoningBudget, samplingToWire, settingsFor } from "./sampling-wire.ts";

test("an unset budget sends no field, and a set one sends the number", () => {
  const base = { temperature: 0.7, topP: 0.95, topK: 40, minP: 0.05, maxTokens: null, extra: {}, samplers: "" };
  assert.deepEqual(samplingToWire({ ...base, reasoningBudget: null }), {
    temperature: 0.7,
    top_p: 0.95,
    top_k: 40,
    min_p: 0.05,
  });
  assert.deepEqual(samplingToWire({ ...base, reasoningBudget: 40 }), {
    temperature: 0.7,
    top_p: 0.95,
    top_k: 40,
    min_p: 0.05,
    reasoning_budget_tokens: 40,
  });
  // Zero is a value, not an absence: llama.cpp's "end immediately".
  assert.deepEqual(samplingToWire({ ...base, reasoningBudget: 0 }), {
    temperature: 0.7,
    top_p: 0.95,
    top_k: 40,
    min_p: 0.05,
    reasoning_budget_tokens: 0,
  });
  assert.deepEqual(
    samplingToWire({ ...base, maxTokens: 512, reasoningBudget: 40 }),
    {
      temperature: 0.7,
      top_p: 0.95,
      top_k: 40,
      min_p: 0.05,
      max_tokens: 512,
      reasoning_budget_tokens: 40,
    },
  );
});

test("the budget box reads empty and -1 as unrestricted and refuses below -1", () => {
  assert.equal(parseReasoningBudget("", 40), null);
  assert.equal(parseReasoningBudget("  ", 40), null);
  assert.equal(parseReasoningBudget("-1", 40), null);
  assert.equal(parseReasoningBudget("0", 40), 0);
  assert.equal(parseReasoningBudget("2000", null), 2000);
  assert.equal(parseReasoningBudget("12.6", null), 13);
  assert.equal(parseReasoningBudget("-2", 40), 40, "kept the last valid value");
  assert.equal(parseReasoningBudget("x", 40), 40);
});

test("another model starts from the defaults and keeps the system prompt", () => {
  const defaults = { system: "", model: null as string | null, temperature: 0.7 };
  const hot = { system: "Be brief.", model: "a", temperature: 2 };
  assert.equal(settingsFor(hot, "a", defaults), hot);
  assert.equal(settingsFor(hot, null, defaults), hot, "nothing is loaded yet");
  const next = { system: "Be brief.", model: "b", temperature: 0.7 };
  assert.deepEqual(settingsFor(hot, "b", defaults), next);
  // Coming back does not bring them back.
  assert.deepEqual(settingsFor(next, "a", defaults), { ...next, model: "a" });
  // Saved before settings had a model.
  const old = { system: "", temperature: 2 } as typeof hot;
  assert.equal(settingsFor(old, "a", defaults).temperature, 0.7);
});

test("the other samplers go under their own names, and only when set", () => {
  const base = { temperature: 0, topP: 1, topK: 0, minP: 0, maxTokens: null, reasoningBudget: null };
  const plain = samplingToWire({ ...base, extra: {}, samplers: " " });
  assert.deepEqual(plain, { temperature: 0, top_p: 1, top_k: 0, min_p: 0 });
  assert.deepEqual(samplingToWire({ ...base, extra: { typical_p: 0.9 }, samplers: "top_k;top_p " }), {
    ...plain,
    typical_p: 0.9,
    samplers: "top_k;top_p",
  });
});
