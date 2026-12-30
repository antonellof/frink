import assert from "node:assert/strict";
import { test } from "node:test";
import { otherTarget } from "./link-target.ts";

test("a link whose text is another address shows where it goes", () => {
  assert.equal(otherTarget("https://a.example/x", "https://b.example/x"), "https://b.example/x");
  assert.equal(otherTarget("a.example", "https://a.example.b.example/"), "https://a.example.b.example/");
  assert.equal(otherTarget("see a.example/x", "https://b.example/"), "https://b.example/");
  // Letters that look like others are written out.
  assert.equal(otherTarget("https://\u0430.example/", "https://\u0430.example/"), "https://xn--80a.example/");
});

test("other links stay as they are", () => {
  for (const [text, href] of [
    ["https://a.example", "https://a.example/"],
    ["a.example/x", "http://a.example/x"],
    ["the docs", "https://b.example/"],
    ["me@a.example", "mailto:me@a.example"],
    ["a.example", "#part"],
  ])
    assert.equal(otherTarget(text, href), null, text);
});
