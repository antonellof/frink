import assert from "node:assert/strict";
import { test } from "node:test";
import { COMMANDS, commandsFor } from "./commands.ts";

test("a slash offers what its word is the start of, and nothing once a message follows", () => {
  const names = (text: string) => commandsFor(text, [...COMMANDS, { name: "Code_review" }]).map((c) => c.name);
  assert.deepEqual(names("/co"), ["compact", "Code_review"]);
  assert.deepEqual(names("/code_r"), ["Code_review"]);
  assert.equal(names("/").length, COMMANDS.length + 1);
  for (const text of ["", "co", " /co", "a /", "/compact now", "/etc/hosts"]) assert.deepEqual(names(text), [], text);
});
