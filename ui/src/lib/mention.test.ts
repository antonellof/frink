import assert from "node:assert/strict";
import { test } from "node:test";
import { found, mentionAt, withMention } from "./mention.ts";

/** `|` is the caret. */
const at = (text: string) => mentionAt(text.replace("|", ""), text.indexOf("|"))?.query ?? null;

test("an @ starts a name after a space or a bracket, and not in a word", () => {
  assert.equal(at("@|"), "");
  assert.equal(at("read @not|es now"), "notes");
  assert.equal(at("(@a|)"), "a");
  assert.equal(at("line\n@a|"), "a");
  assert.equal(at("me@example|"), null);
  assert.equal(at("|@a"), null);
  assert.equal(at("no"), null);
});

test("a name holds single spaces, and ends at two or at a comma", () => {
  assert.equal(at("@my not|es"), "my notes");
  assert.equal(at("@my  not|"), null);
  assert.equal(at("@ not|"), null);
  assert.equal(at("@a, b|"), null);
});

test("a pick takes the place of what was typed, and leaves the rest", () => {
  const text = "compare @no with that";
  assert.deepEqual(withMention(text, mentionAt(text, 11)!, "notes.md"), { text: "compare notes.md with that", caret: 16 });
  assert.deepEqual(withMention("@no", mentionAt("@no", 3)!, "notes.md"), { text: "notes.md ", caret: 9 });
});

test("names that start with the words come first, then those that hold them", () => {
  const items = ["old notes", "Notes", "log"].map((name) => ({ name, also: name === "log" ? "file:///notes/x" : "" }));
  assert.deepEqual(found(items, " notes").map((i) => i.name), ["Notes", "old notes", "log"]);
  assert.deepEqual(found(items, "zz"), []);
  assert.equal(found(Array.from({ length: 99 }, () => items[0]), "").length, 50);
});
