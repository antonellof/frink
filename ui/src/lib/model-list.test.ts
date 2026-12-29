import assert from "node:assert/strict";
import { test } from "node:test";
import { sortedModels } from "./model-list.ts";

const m = (id: string, size_bytes: number, arch = "llama") => ({ id, size_bytes, arch, path: `/m/${id}.gguf` });
const all = [m("b-10", 5), m("b-9", 7), m("mmproj-b", 9, "clip"), m("star", 1), m("on", 2)];
const ids = (query: string, sort: "name" | "large" | "small") =>
  sortedModels(all, query, sort, "on", ["star"]).map((x) => x.id);

test("the loaded and the starred lead, and helpers come last, in every order", () => {
  assert.deepEqual(ids("", "name"), ["on", "star", "b-9", "b-10", "mmproj-b"]);
  assert.deepEqual(ids("", "large"), ["on", "star", "b-9", "b-10", "mmproj-b"]);
  assert.deepEqual(ids("", "small"), ["on", "star", "b-10", "b-9", "mmproj-b"]);
});

test("a search wants every word, in the name or the family", () => {
  assert.deepEqual(ids("CLIP b", "name"), ["mmproj-b"]);
  assert.deepEqual(ids("nothing", "name"), []);
});
