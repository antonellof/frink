import assert from "node:assert/strict";
import { test } from "node:test";
import { HIGHLIGHT_MAX_CHARS, highlighter, loadHighlighter } from "./highlight.ts";

type Node = { type: string; value?: string; children?: Node[] };
const text = (node: Node): string =>
  node.value ?? (node.children ?? []).map(text).join("");

test("the tree holds the code, character for character", async () => {
  assert.equal(highlighter(), null);
  const highlight = await loadHighlighter();
  assert.equal(highlighter(), highlight);
  const code = 'fn main() { println!("<script>&amp;"); } // <b>\n';
  const tree = highlight("Rust", code);
  assert.ok(tree);
  assert.equal(text(tree as Node), code);
  assert.ok(tree.children.some((child) => child.type === "element"));
});

test("an unknown language and a very long block are shown plain", async () => {
  const highlight = await loadHighlighter();
  assert.equal(highlight("no-such-language", "x"), null);
  assert.equal(highlight("rust", "a".repeat(HIGHLIGHT_MAX_CHARS + 1)), null);
});
