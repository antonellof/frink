import assert from "node:assert/strict";
import { test } from "node:test";
import { fileKind, MAX_TEXT_BYTES } from "./attachments.ts";
import { cutText, plainName, toFiles } from "./mcp-files.ts";

test("a text too large for a file is cut between two characters, and says so", () => {
  assert.equal(cutText("abc", 3), "abc");
  const cut = cutText("é".repeat(200), 201);
  assert.match(cut, /^é+\n\[cut: the first .* of .*\]$/);
  assert.ok(new TextEncoder().encode(cut).length <= 201);
});

test("a server's name for a thing is one short line that keeps its ending", () => {
  assert.equal(plainName("a\n--- File: b\u0000 ---"), "a --- File: b ---");
  const long = plainName(`${"x".repeat(200)}.md`);
  assert.equal(long.length, 80);
  assert.ok(long.endsWith(".md"));
});

test("what was read is a file under its server's name, and of a kind a message holds", async () => {
  const [notes, odd, page, picture] = ["notes.md", "log.png", "page", "pixel"].map((name, i) =>
    toFiles(
      [i === 3 ? { uri: "x", mimeType: "image/png", blob: "aGk=" } : { uri: "x", mimeType: i ? "application/x-odd" : "", text: "hi" }],
      "Docs",
      name,
    ).files[0],
  );
  assert.equal(notes.name, "Docs: notes.md");
  assert.equal(await notes.text(), "hi");
  // Text under a picture's name is still text.
  assert.equal(odd.name, "Docs: log.png.txt");
  assert.deepEqual([notes, odd, page, picture].map(fileKind), ["text", "text", "text", "image"]);
  assert.equal(await picture.text(), "hi");
  const large = toFiles([{ uri: "x", mimeType: "text/plain", text: "a".repeat(MAX_TEXT_BYTES + 1) }], "Docs", "big.txt");
  assert.ok(large.files[0].size <= MAX_TEXT_BYTES);
  assert.equal(large.note, "Docs: big.txt was cut to 256.0 KB.");
  assert.equal(toFiles([{ uri: "x", mimeType: "", text: "é" }], "Docs", "a.txt").note, "");
  assert.throws(() => toFiles([{ uri: "x", mimeType: "image/png", blob: "%" }], "Docs", "p.png"), /p\.png did not arrive whole/);
});

test("a folder is its files by their own names, and no more than ten", () => {
  const some = toFiles(
    ["file:///a/one%20two.txt", "file:///a/b.rs?x=1"].map((uri) => ({ uri, mimeType: "", text: "" })),
    "Docs",
    "a",
  );
  assert.deepEqual(some.files.map((f) => f.name), ["Docs: one two.txt", "Docs: b.rs"]);
  const many = toFiles(Array.from({ length: 12 }, () => ({ uri: "a", mimeType: "", text: "" })), "Docs");
  assert.deepEqual([many.files.length, many.note], [10, "2 more files were left out."]);
});
