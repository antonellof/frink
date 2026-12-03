// How a runnable block lays itself out: which blocks get Code / Preview
// tabs, when the code folds behind "Show code", and what the status
// line says and how it looks.
//
// What is worth pinning: a page run swaps code for preview while a
// worker run never does, code folds only when the run drew something
// and the code is long, the reader's own choice beats the default, and
// a failure or a timeout is drawn as an error while a stop is not.

import assert from "node:assert/strict";
import { test } from "node:test";

import { initialRun, reduceRun, type RunState } from "./run-code.ts";
import {
  COLLAPSE_LINES,
  codeCollapsed,
  hasVisualOutput,
  lineCount,
  offersTabs,
  RUN_VERB,
  statusText,
  statusTone,
} from "./run-view.ts";

const lines = (n: number) => Array.from({ length: n }, (_, i) => `x${i}`).join("\n");

function ran(frame: boolean, images = 0): RunState {
  let s = initialRun(frame);
  s = reduceRun(s, { kind: "status", phase: "running" }, 100);
  for (let i = 0; i < images; i++) {
    s = reduceRun(s, { kind: "image", mime: "image/png", data: "iVBORw0KGgoAAAA=" }, 110);
  }
  return reduceRun(s, { kind: "done" }, 112.5);
}

test("only a run whose output is a page offers Code / Preview tabs", () => {
  assert.equal(offersTabs("html", "<p>hi</p>"), true);
  assert.equal(offersTabs("javascript", "document.body.append('x')"), true);
  assert.equal(offersTabs("javascript", "1 + 1"), false);
  assert.equal(offersTabs("python", "import matplotlib"), false);
});

test("the start button says Preview for HTML and Run otherwise", () => {
  assert.equal(RUN_VERB.html, "Preview");
  assert.equal(RUN_VERB.javascript, "Run");
  assert.equal(RUN_VERB.python, "Run");
});

test("lineCount ignores one trailing newline", () => {
  assert.equal(lineCount(""), 0);
  assert.equal(lineCount("a"), 1);
  assert.equal(lineCount("a\n"), 1);
  assert.equal(lineCount("a\nb\n\n"), 3);
});

test("a run drew something when it has a frame or a figure", () => {
  assert.equal(hasVisualOutput(null), false);
  assert.equal(hasVisualOutput(ran(false)), false);
  assert.equal(hasVisualOutput(ran(true)), true);
  assert.equal(hasVisualOutput(ran(false, 1)), true);
});

test("long code folds once the run drew something, and the reader's choice wins", () => {
  const long = lines(COLLAPSE_LINES + 1);
  const short = lines(COLLAPSE_LINES);
  // Before a run, or with text output only, the code stays open.
  assert.equal(codeCollapsed(long, null, null), false);
  assert.equal(codeCollapsed(long, ran(false), null), false);
  // A figure folds long code, not short code.
  assert.equal(codeCollapsed(long, ran(false, 1), null), true);
  assert.equal(codeCollapsed(short, ran(false, 1), null), false);
  // Show code and Hide code override the default either way.
  assert.equal(codeCollapsed(long, ran(false, 1), true), false);
  assert.equal(codeCollapsed(short, ran(false), false), true);
});

test("the status line reads and looks like what happened", () => {
  const done = ran(false);
  assert.equal(statusText(done, "python"), "Finished in 13 ms");
  assert.equal(statusText(ran(true), "html"), "Loaded in 13 ms");
  assert.equal(statusTone("done"), "ok");

  const loading = initialRun(false);
  assert.equal(statusText(loading, "python"), "Loading Python");
  assert.equal(statusTone("loading"), "busy");
  assert.equal(statusTone("running"), "busy");

  const failed = reduceRun(
    reduceRun(loading, { kind: "status", phase: "running" }, 0),
    { kind: "done", error: "boom" },
    2000,
  );
  assert.equal(statusText(failed, "javascript"), "Failed in 2.00 s");
  assert.equal(statusTone(failed.phase), "error");
  assert.equal(statusTone("timeout"), "error");
  // Stopping is the reader's own act, not an error.
  assert.equal(statusTone("stopped"), "muted");
});
