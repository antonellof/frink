// What a message carries beside its text, on the way out and back.
//
// A dropped image is silent in both directions: the model answers a
// question about a picture it never got, or a reloaded chat shows a
// question about nothing.

import assert from "node:assert/strict";
import { test } from "node:test";

import { attachedTo, fileKind, fitWithin, isImageData, pagePixels, pageText, parseAttached, pastedName } from "./attachments.ts";
import { initialTitle, pendingAppend, toBranchable, type Conversation } from "./conversations.ts";
import { historyToWire, sendsImages } from "./history-wire.ts";

const PNG = "data:image/png;base64,iVBORw0KGgo=";
const image = { kind: "image" as const, name: "cat.png", data: PNG };
const notes = { kind: "text" as const, name: "notes.md", data: "# Notes" };

test("a user turn with an image goes as parts, the image first", () => {
  assert.deepEqual(
    historyToWire([{ role: "user", text: "What is it?", failed: false, files: [notes, image] }]),
    [
      {
        role: "user",
        content: [
          { type: "image_url", image_url: { url: PNG } },
          { type: "text", text: "--- File: notes.md ---\n# Notes\n\nWhat is it?" },
        ],
      },
    ],
  );
});

test("a text file alone keeps the content a plain string", () => {
  const turns = [{ role: "user", text: "", failed: false, files: [notes] }];
  assert.deepEqual(historyToWire(turns), [
    { role: "user", content: "--- File: notes.md ---\n# Notes" },
  ]);
  assert.equal(sendsImages(turns), false);
});

test("an image with no words is still a turn", () => {
  const turns = [{ role: "user", text: "", failed: false, files: [image] }];
  assert.equal(historyToWire(turns).length, 1);
  assert.equal(sendsImages(turns), true);
});

test("an image request and its answer are not replayed to the model", () => {
  const wire = historyToWire([
    { role: "user", text: "hello", failed: false },
    { role: "assistant", text: "hi", failed: false },
    { role: "user", text: "a red apple", failed: false, imageRequest: true },
    { role: "assistant", text: "", failed: false },
    { role: "user", text: "thanks", failed: false },
  ]);
  assert.deepEqual(wire.map((m) => m.content), ["hello", "hi", "thanks"]);
});

const user = {
  id: "u1",
  role: "user",
  content: [{ type: "text", text: "What is it?" }],
  attachments: [
    { type: "image", name: "cat.png", content: [{ type: "image", image: PNG }] },
    { type: "document", name: "notes.md", content: [{ type: "text", text: "# Notes" }] },
  ],
  metadata: { custom: { keep: 1 } },
};

test("a message's files are stored, and come back where they were", () => {
  const { messages } = pendingAppend(
    {
      headId: "a1",
      messages: [
        { parentId: null, message: user },
        {
          parentId: "u1",
          message: { id: "a1", role: "assistant", content: [{ type: "image", image: PNG }] },
        },
      ],
    },
    new Set(),
  );
  assert.equal(messages[0]?.content, "What is it?");
  assert.deepEqual(messages[0]?.metadata, { custom: { keep: 1, attachments: [image, notes] } });

  const stored = {
    head_id: "a1",
    messages: messages.map((m) => ({ ...m, created_at: 0 })),
  } as Conversation;
  const [first, second] = toBranchable(stored).items.map((item) => item.message);
  assert.deepEqual(attachedTo(first!), [image, notes]);
  // Held once: the copy in the metadata is gone.
  assert.deepEqual(first?.metadata, { custom: { keep: 1 } });
  assert.deepEqual(second?.content.filter((p) => p.type === "image"), [
    { type: "image", image: PNG, filename: "image" },
  ]);
  assert.equal(second?.attachments, undefined);
});

test("only inline raster images are images", () => {
  assert.ok(isImageData(PNG));
  for (const bad of [
    "https://example.com/cat.png",
    "data:image/svg+xml;base64,PHN2Zz4=",
    "data:text/html;base64,PGI+",
    'data:image/png;base64,iVBO"onload=',
    null,
  ]) {
    assert.equal(isImageData(bad), false, String(bad));
  }
  assert.deepEqual(parseAttached([image, { ...image, data: "https://x/y.png" }, 3, null]), [image]);
  assert.deepEqual(parseAttached("x"), []);
});

test("a file is an image, text, or neither", () => {
  const kind = (name: string, type = "") => fileKind({ name, type });
  assert.equal(kind("photo.HEIC"), "image");
  assert.equal(kind("clip", "image/webp"), "image");
  assert.equal(kind("logo.svg", "image/svg+xml"), "svg");
  assert.equal(kind("paper.PDF"), "pdf");
  assert.equal(kind("paper", "application/pdf"), "pdf");
  assert.equal(kind("main.rs"), "text");
  assert.equal(kind("Dockerfile"), "text");

  assert.equal(kind("song.mp3", "audio/mpeg"), null);
});

test("a large image is scaled to fit and a small one is left alone", () => {
  assert.deepEqual(fitWithin(4032, 3024, 1536), { width: 1536, height: 1152 });
  assert.deepEqual(fitWithin(640, 480, 1536), { width: 640, height: 480 });
  assert.deepEqual(fitWithin(10000, 1, 1536), { width: 1536, height: 1 });
});

test("a chat that opens with only a picture is named after it", () => {
  const turn = (content: string) => ({
    id: "u",
    parent_id: null,
    role: "user" as const,
    content,
    metadata: { custom: { attachments: [image] } },
  });
  assert.equal(initialTitle([turn("")]), "cat.png");
  assert.equal(initialTitle([turn("What is it?")]), undefined);
  assert.equal(initialTitle([]), undefined);
});

test("a pasted text gets a name no other file has", () => {
  assert.equal(pastedName([]), "pasted.txt");
  assert.equal(pastedName(["a.md", "pasted.txt", "pasted-2.txt"]), "pasted-3.txt");
});

test("a PDF page keeps its lines, and its marks are not words", () => {
  const items = [{ str: "One " }, { str: "line", hasEOL: true }, { type: "beginMarkedContent" }, { str: "two", hasEOL: true }];
  assert.equal(pageText(items), "One line\ntwo");
});

test("a PDF page is as sharp as asked, and no larger than an image unless asked", () => {
  assert.deepEqual(pagePixels(200, 400, 72), { width: 200, height: 400 });
  assert.deepEqual(pagePixels(600, 840, 144), { width: 1097, height: 1536 });
  assert.deepEqual(pagePixels(600, 720, 216), { width: 1800, height: 2160 });
});
