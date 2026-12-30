import assert from "node:assert/strict";
import { test } from "node:test";
import { modelName } from "./model-name.ts";

const parts = (id: string) => {
  const { name, size, tags, quant } = modelName(id);
  return [name, size, tags.join(" "), quant];
};

test("a file's name and a model's own name read the same", () => {
  assert.deepEqual(parts("Llama-3.2-1B-Instruct-Q4_K_M"), ["Llama-3.2", "1B", "Instruct", "Q4_K_M"]);
  assert.equal(parts("M-9B-NVFP4").at(-1), "NVFP4");
  assert.deepEqual(parts("Llama 3.2 1B Instruct"), ["Llama-3.2", "1B", "Instruct", null]);
});

test("the sizes and quants models come in", () => {
  assert.deepEqual(parts("gemma-4-E2B-it-Q4_0.gguf"), ["gemma-4", "E2B", "it", "Q4_0"]);
  assert.deepEqual(parts("LFM2.5-8B-A1B-Uncensored-Gaston-Q4_K_M"), ["LFM2.5", "8B-A1B", "Uncensored Gaston", "Q4_K_M"]);
  assert.deepEqual(parts("Mixtral-8x7B-v0.1-BF16"), ["Mixtral", "8x7B", "v0.1", "BF16"]);
});

test("a name without a size is left whole", () => {
  assert.deepEqual(parts("qwen-image-2.1"), ["qwen-image-2.1", null, "", null]);
  assert.deepEqual(parts("7B"), ["7B", null, "", null]);
  assert.deepEqual(parts("Q8_0"), ["Q8_0", null, "", null]);
  assert.deepEqual(parts(""), ["", null, "", null]);
});
