import assert from "node:assert/strict";
import { test } from "node:test";
import type { ModelEntry } from "./api.ts";
import { menuSections, NO_MARKS, parseMarks, toggled, used, type Marks } from "./model-marks.ts";

const MODELS = "abcdefg".split("").map((id) => ({ id, arch: "llama", quant: id === "g" ? "Q8_0" : "Q4_0" }) as ModelEntry);
const menu = (marks: Partial<Marks>, active: string | null = null, query = "", models = MODELS) =>
  menuSections(models, { ...NO_MARKS, ...marks }, active, query).map((s) => [
    s.label,
    s.models.map((m) => m.id).join(""),
  ]);

test("each model is listed once, starred ones first", () => {
  assert.deepEqual(menu({}), [[null, "abcdefg"]]);
  assert.deepEqual(menu({ starred: ["c", "gone"], recent: ["c", "b"] }), [
    ["Starred", "c"],
    ["Recent", "b"],
    ["All", "adefg"],
  ]);
  assert.deepEqual(menu({ recent: ["b"] }, null, "", MODELS.slice(0, 3)), [[null, "abc"]]);
});

test("a hidden model is out of the menu, unless loaded or searched for", () => {
  assert.deepEqual(menu({ hidden: ["a", "g"] }, "a"), [[null, "abcdef"]]);
  assert.deepEqual(menu({ hidden: ["g"] }, null, "q8 LLAMA"), [[null, "g"]]);
  assert.deepEqual(menu({}, null, "q9"), []);
});

test("a star and hiding exclude each other", () => {
  const starred = toggled({ ...NO_MARKS, hidden: ["a", "b"] }, "starred", "a");
  assert.deepEqual(starred, { starred: ["a"], hidden: ["b"], recent: [] });
  assert.deepEqual(toggled(starred, "hidden", "a"), { starred: [], hidden: ["b", "a"], recent: [] });
  assert.deepEqual(toggled(starred, "starred", "a").starred, []);
});

test("the last three used are kept, the newest first", () => {
  const all = ["a", "b", "c", "a", "d"].reduce(used, NO_MARKS);
  assert.deepEqual(all.recent, ["d", "a", "c"]);
  assert.equal(used(all, "d"), all);
  assert.deepEqual(["a", "b", "a"].reduce(used, NO_MARKS).recent, ["a", "b"]);
});

test("what is stored is checked", () => {
  assert.deepEqual(parseMarks({ starred: ["a", 1], hidden: "b" }), { ...NO_MARKS, starred: ["a"] });
  assert.deepEqual(parseMarks(null), NO_MARKS);
});
