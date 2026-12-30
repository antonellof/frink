// Which files can be chatted with, and which projector goes with which
// model. A missed pair is silent: the model loads and cannot see.

import assert from "node:assert/strict";
import { test } from "node:test";

import type { ModelEntry } from "./api.ts";
import { canChat, fileKindOf, loadBody, modelStem, projectorFor, servedLabel } from "./model-files.ts";

const entry = (id: string, arch: string | null, path = `/m/${id}.gguf`): ModelEntry => ({
  id,
  arch,
  path,
});
const models = [
  entry("Qwen2.5-VL-3B-Instruct-Q4_K_M", "qwen2vl"),
  entry("Llama-3.2-1B-Instruct-Q4_K_M", "llama"),
  entry("mmproj-Qwen2.5-VL-3B-Instruct-Q8_0", "clip"),
  entry("mmproj-model-f16", "clip"),
  entry("stable-diffusion-v1-5-Q8_0", null),
];

test("a projector and an image model are not chat models", () => {
  assert.deepEqual(models.map(fileKindOf), ["model", "model", "projector", "projector", "other"]);
  assert.equal(fileKindOf(entry("kimi", null, "/m/kimi")), "model");
});

test("a projector is found by its model's name, whatever either's quant", () => {
  assert.equal(projectorFor(models[0]!, models)?.id, "mmproj-Qwen2.5-VL-3B-Instruct-Q8_0");
  assert.equal(projectorFor(models[1]!, models), null);
  assert.equal(projectorFor(models[2]!, models), null);
  for (const id of [
    "Qwen2.5-VL-3B-Instruct-mmproj-f16",
    "Qwen2.5-VL-3B-Instruct.mmproj-Q8_0",
    "mmproj-Qwen2.5-VL-3B-Instruct-BF16",
    "Qwen2.5-VL-3B-Instruct-IQ4_XS",
    "Qwen2.5-VL-3B-Instruct-UD-Q4_K_XL",
  ]) {
    assert.equal(modelStem(id), "qwen2.5-vl-3b-instruct", id);
  }
  // The size is part of the name; only the quant goes.
  assert.notEqual(modelStem("Qwen2.5-VL-7B-Instruct-Q4_K_M"), "qwen2.5-vl-3b-instruct");
});

test("a load names the projector when there is one", () => {
  assert.deepEqual(loadBody(models[0]!.id, models), {
    id: models[0]!.id,
    mmproj: "mmproj-Qwen2.5-VL-3B-Instruct-Q8_0",
  });
  assert.deepEqual(loadBody(models[1]!.id, models), { id: models[1]!.id });
});

test("the serving model is called by its file, not by a hash inside it", () => {
  const hash = "4cd563d5a96af9e7c738b76cd89a0a200db7608f";
  assert.equal(servedLabel(hash, "/m/LFM2.5-1.2B-Q4_K_M.gguf"), "LFM2.5-1.2B-Q4_K_M");
  assert.equal(servedLabel(hash, "C:\\m\\big-00001-of-00003.gguf"), "big");
  assert.equal(servedLabel("m", undefined), "m");
  assert.equal(servedLabel("m", ""), "m");
});

test("a model that only embeds is not offered for a chat", () => {
  const can = (arch: string | null, path = "/m/a.gguf") => canChat({ arch, path });
  assert.ok(can("llama"));
  assert.ok(can(null, "/m/checkpoint"));
  for (const arch of ["bert", "nomic-bert", "gemma-embedding", "clip", null]) assert.ok(!can(arch), `${arch}`);
});

test("a model with files missing is not offered for a chat", () => {
  const split = { arch: "llama", path: "/m/a-00001-of-00005.gguf" };
  assert.ok(canChat(split));
  assert.ok(!canChat({ ...split, incomplete: true }));
});
