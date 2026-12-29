import assert from "node:assert/strict";
import { test } from "node:test";

import { iconOf, makerOf } from "./model-maker.ts";

test("a maker is told from the start of a model's name", () => {
  const makers = {
    "Llama-3.2-1B-Instruct-Q4_K_M": "meta-models",
    "Llama 3.2 1B Instruct": "meta-models",
    "unsloth/Qwen3-8B-GGUF": "Qwen",
    "mmproj-Qwen2.5-VL-3B-Instruct-Q8_0": "Qwen",
    "gemma-4-E2B-it-Q4_0": "google",
    "LFM2.5-1.2B-Instruct": "LiquidAI",
    phi4: "microsoft",
    "DeepSeek-R1-Distill-Qwen-7B": "deepseek-ai",
  };
  for (const [model, maker] of Object.entries(makers)) assert.equal(makerOf(model), maker, model);
});

test("a name is matched by whole words, and an unknown one has no maker", () => {
  for (const model of ["philosopher-7B", "hybrid-3B", "my-llama", "", "4cd563d5"])
    assert.equal(makerOf(model), null, model);
});

test("only the maker is in the address", () => {
  assert.equal(iconOf("01-ai"), "https://huggingface.co/api/avatars/01-ai");
});
