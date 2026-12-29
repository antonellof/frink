import assert from "node:assert/strict";
import { test } from "node:test";
import { MAX_DRAFTS, withDraft, type Drafts } from "./drafts.ts";

test("a draft replaces the chat's last one, and blank text removes it", () => {
  const one = withDraft({}, "a", "hello");
  assert.deepEqual(withDraft(one, "a", "hello there"), { a: "hello there" });
  assert.deepEqual(withDraft(one, "a", "  \n"), {});
});

test("the oldest draft goes first", () => {
  let drafts: Drafts = {};
  for (let i = 0; i < MAX_DRAFTS; i++) drafts = withDraft(drafts, `c${i}`, "x");
  drafts = withDraft(drafts, "c0", "again");
  drafts = withDraft(drafts, "last", "x");
  assert.equal(Object.keys(drafts).length, MAX_DRAFTS);
  assert.equal(drafts.c0, "again");
  assert.equal(drafts.c1, undefined);
});
