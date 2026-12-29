import assert from "node:assert/strict";
import { test } from "node:test";
import { cleanTitle, isFirstLine, titleRequest } from "./chat-title.ts";

test("the name is taken out of what a model puts around it", () => {
  for (const written of [
    "Rome in three days",
    '"Rome in three days."',
    "Title: **Rome in three days**",
    "**Title: Rome in three days**\n\nHere is why",
    "<think>\nhm\n</think>\n\n## Rome  in three days",
  ])
    assert.equal(cleanTitle(written), "Rome in three days");
  assert.equal(cleanTitle("Is C# fast?"), "Is C# fast?");
});

test("no name is better than a wrong one", () => {
  for (const written of ["", " \n", '""', "<think>still thinking", "word ".repeat(30)])
    assert.equal(cleanTitle(written), null);
});

test("a title a person gave is left alone", () => {
  assert.equal(isFirstLine("Plan a trip to…", "Plan a trip to Rome\nplease"), true);
  assert.equal(isFirstLine("Plan a trip to Rome", "Plan  a trip to Rome"), true);
  assert.equal(isFirstLine(null, "x"), true);
  assert.equal(isFirstLine("Holidays", "Plan a trip"), false);
});

test("a long exchange is not sent whole", () => {
  assert.ok(titleRequest("q".repeat(9000), "a".repeat(9000)).length < 3300);
});

test("the reader's own words ask for the title, and the exchange is not read as a template", () => {
  assert.equal(titleRequest("a {{ASSISTANT}} $&", "b", "T: {{USER}} / {{ASSISTANT}}"), "T: a {{ASSISTANT}} $& / b");
  assert.equal(titleRequest("q", "a", "  "), titleRequest("q", "a"));
});
