// Running a model's code block: which fences get a Run button, the
// output cap, the message protocol and the run state.
//
// What is worth pinning: a fence that is not one of the runnable
// languages is text, a cap that splits a surrogate pair would render a
// replacement character, a message the sandbox sends is untrusted and
// is dropped rather than rendered when it is malformed, and a run that
// has ended never moves again.

import assert from "node:assert/strict";
import { test } from "node:test";

import {
  describeValue,
  FRAME_MAX_HEIGHT,
  frameHeight,
  IMAGE_MAX_CHARS,
  initialRun,
  isPngBase64,
  MAX_IMAGES,
  normalizeIndexUrl,
  parseSandboxEvent,
  reduceRun,
  runnableLanguage,
  runTarget,
  SANDBOX_SOURCE,
  takeWithin,
  type RunState,
} from "./run-code.ts";

test("only JavaScript, Python and HTML fences are runnable", () => {
  for (const js of ["js", "javascript", "mjs", "JS", " JavaScript "]) {
    assert.equal(runnableLanguage(js), "javascript", js);
  }
  for (const py of ["py", "python", "python3", "Python"]) {
    assert.equal(runnableLanguage(py), "python", py);
  }
  for (const html of ["html", "HTML", "htm"]) {
    assert.equal(runnableLanguage(html), "html", html);
  }
  for (const no of ["", "ts", "typescript", "jsx", "sh", "bash", "pycon", "text", "xml", "svg"]) {
    assert.equal(runnableLanguage(no), null, no);
  }
  // Object.prototype keys are text, not a crash or a runtime.
  for (const proto of ["constructor", "__proto__", "toString", "hasOwnProperty"]) {
    assert.equal(runnableLanguage(proto), null, proto);
  }
  assert.equal(runnableLanguage(undefined), null);
  assert.equal(runnableLanguage(null), null);
});

test("code that names the page runs in a frame, other code in a worker", () => {
  assert.equal(runTarget("html", "<p>hi</p>"), "frame");
  for (const dom of [
    'const c = document.createElement("canvas");',
    "window.innerWidth",
    "requestAnimationFrame(draw)",
    "el instanceof HTMLCanvasElement",
    "const img = new Image();",
  ]) {
    assert.equal(runTarget("javascript", dom), "frame", dom);
  }
  for (const pure of [
    "console.log([1, 2, 3].map((x) => x * 2))",
    "const documents = 3; documents + 1",
    "const windowSize = 4;",
    "fetch('/v1/models')",
  ]) {
    assert.equal(runTarget("javascript", pure), "worker", pure);
  }
  // Python always runs in its worker, whatever it names.
  assert.equal(runTarget("python", "from js import document"), "worker");
});

test("a frame's reported height is bounded", () => {
  assert.equal(frameHeight(120.2), 121);
  assert.equal(frameHeight(0), 0);
  assert.equal(frameHeight(-5), 0);
  assert.equal(frameHeight(Number.NaN), 0);
  assert.equal(frameHeight(Number.POSITIVE_INFINITY), 0);
  assert.equal(frameHeight(1e9), FRAME_MAX_HEIGHT);
});

/** A real 1x1 PNG, base64. */
const PNG =
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=";

test("only base64 PNG within the size limit is an image", () => {
  assert.ok(isPngBase64(PNG));
  // Not PNG, not base64, or too big: dropped.
  assert.equal(isPngBase64("PHN2ZyBvbmxvYWQ9YWxlcnQoMSk+"), false); // "<svg onload=alert(1)>"
  assert.equal(isPngBase64(`${PNG}"><script>`), false);
  assert.equal(isPngBase64("iVBORw0KGgo"), false);
  assert.equal(isPngBase64("iVBORw0KGgo" + "A".repeat(IMAGE_MAX_CHARS)), false);
});

test("the cap keeps a prefix and never splits a surrogate pair", () => {
  assert.equal(takeWithin(0, "hello", 10), "hello");
  assert.equal(takeWithin(7, "hello", 10), "hel");
  assert.equal(takeWithin(10, "hello", 10), "");
  assert.equal(takeWithin(12, "hello", 10), "");
  // "a😀b": the emoji is two code units at 1..3. Room for 2 would end
  // between its halves, so only "a" is kept.
  assert.equal(takeWithin(0, "a😀b", 2), "a");
  assert.equal(takeWithin(0, "a😀b", 3), "a😀");
});

test("values print as a console prints them, and never throw", () => {
  assert.equal(describeValue("hi"), '"hi"');
  assert.equal(describeValue(42), "42");
  assert.equal(describeValue(-0), "-0");
  assert.equal(describeValue(10n), "10n");
  assert.equal(describeValue(undefined), "undefined");
  assert.equal(describeValue(null), "null");
  assert.equal(describeValue([1, "a", [true]]), '[1, "a", [true]]');
  assert.equal(describeValue({ a: 1, "b c": 2 }), '{a: 1, "b c": 2}');
  assert.equal(describeValue(new Map([["k", 1]])), 'Map(1) {"k" => 1}');
  assert.equal(describeValue(new Set([1, 2])), "Set(2) {1, 2}");
  assert.equal(describeValue(new TypeError("bad")), "TypeError: bad");
  assert.equal(describeValue(function named() {}), "[Function named]");
  class Point {
    x = 1;
  }
  assert.equal(describeValue(new Point()), "Point {x: 1}");

  const loop: Record<string, unknown> = { a: 1 };
  loop.self = loop;
  assert.equal(describeValue(loop), "{a: 1, self: [Circular]}");
  // A value seen twice but not inside itself is not circular.
  const shared = { n: 1 };
  assert.equal(describeValue([shared, shared]), "[{n: 1}, {n: 1}]");

  assert.equal(describeValue([[[[[1]]]]]), "[[[[[Array]]]]]");
  const long = Array.from({ length: 105 }, (_, i) => i);
  assert.match(describeValue(long), /, 99, \.\.\. 5 more\]$/);

  const hostile = {
    get boom() {
      throw new Error("no");
    },
  };
  assert.equal(describeValue(hostile), "[unprintable value]");
});

test("a Pyodide URL must fit a CSP source list as one path", () => {
  assert.equal(
    normalizeIndexUrl("https://cdn.example/pyodide/v1/full"),
    "https://cdn.example/pyodide/v1/full/",
  );
  assert.equal(normalizeIndexUrl("http://127.0.0.1:8000/py/"), "http://127.0.0.1:8000/py/");
  for (const bad of [
    "",
    "   ",
    "not a url",
    "file:///tmp/pyodide/",
    "javascript:alert(1)",
    "https://cdn.example/a?x=1",
    "https://cdn.example/a#x",
    "https://user:pw@cdn.example/a/",
    "https://cdn.example/a;b/",
    "https://cdn.example/a,b/",
    "https://cdn.example/it's/",
  ]) {
    assert.equal(normalizeIndexUrl(bad), null, bad);
  }
  assert.equal(normalizeIndexUrl(undefined), null);
});

const ev = (m: Record<string, unknown>) => parseSandboxEvent({ source: SANDBOX_SOURCE, ...m });

test("sandbox messages are validated, not trusted", () => {
  assert.deepEqual(ev({ kind: "ready" }), { kind: "ready" });
  assert.deepEqual(ev({ kind: "output", id: "r1", stream: "stderr", text: "x" }), {
    kind: "output",
    id: "r1",
    stream: "stderr",
    text: "x",
  });
  assert.deepEqual(ev({ kind: "status", id: "r1", phase: "loading", detail: "numpy" }), {
    kind: "status",
    id: "r1",
    phase: "loading",
    detail: "numpy",
  });
  assert.deepEqual(ev({ kind: "done", id: "r1", result: "3", error: 7 }), {
    kind: "done",
    id: "r1",
    result: "3",
  });

  // Wrong tag, missing id, unknown kind, wrong types: all dropped.
  assert.equal(parseSandboxEvent({ kind: "ready" }), null);
  assert.equal(parseSandboxEvent({ source: "other", kind: "ready" }), null);
  assert.equal(parseSandboxEvent(null), null);
  assert.equal(parseSandboxEvent("ready"), null);
  assert.equal(ev({ kind: "output", stream: "stdout", text: "x" }), null);
  assert.equal(ev({ kind: "output", id: "", stream: "stdout", text: "x" }), null);
  assert.equal(ev({ kind: "output", id: "r1", stream: "html", text: "x" }), null);
  assert.equal(ev({ kind: "output", id: "r1", stream: "stdout", text: { toString: 1 } }), null);
  assert.equal(ev({ kind: "status", id: "r1", phase: "finished" }), null);
  assert.equal(ev({ kind: "eval", id: "r1" }), null);

  // A frame's size and a figure are checked as strictly.
  assert.deepEqual(ev({ kind: "size", id: "r1", height: 80 }), {
    kind: "size",
    id: "r1",
    height: 80,
  });
  assert.equal(ev({ kind: "size", id: "r1", height: "80" }), null);
  assert.equal(ev({ kind: "size", id: "r1", height: Number.NaN }), null);
  assert.deepEqual(ev({ kind: "image", id: "r1", mime: "image/png", data: PNG }), {
    kind: "image",
    id: "r1",
    mime: "image/png",
    data: PNG,
  });
  assert.equal(ev({ kind: "image", id: "r1", mime: "image/svg+xml", data: PNG }), null);
  assert.equal(ev({ kind: "image", id: "r1", mime: "image/png", data: "<svg/>" }), null);
});

const step = (s: RunState, ...actions: Parameters<typeof reduceRun>[1][]) =>
  actions.reduce((acc, a) => reduceRun(acc, a, 100, 10), s);

test("output is merged per stream and capped across the whole run", () => {
  const s = step(
    initialRun(),
    { kind: "status", phase: "running" },
    { kind: "output", stream: "stdout", text: "ab" },
    { kind: "output", stream: "stdout", text: "cd" },
    { kind: "output", stream: "stderr", text: "EF" },
    { kind: "output", stream: "stdout", text: "ghijkl" },
    { kind: "output", stream: "stdout", text: "never" },
  );
  assert.deepEqual(s.chunks, [
    { stream: "stdout", text: "abcd" },
    { stream: "stderr", text: "EF" },
    { stream: "stdout", text: "ghij" },
  ]);
  assert.equal(s.used, 10);
  assert.equal(s.truncated, true);
  assert.equal(s.phase, "running");
  assert.equal(s.startedAt, 100);
});

test("the result shares the cap; the error is always shown", () => {
  const full = step(
    initialRun(),
    { kind: "output", stream: "stdout", text: "123456789" },
    { kind: "done", result: "abc", error: "Boom: something long" },
  );
  assert.equal(full.phase, "failed");
  assert.equal(full.result, "a");
  assert.equal(full.error, "Boom: something long");
  assert.equal(full.truncated, true);

  const ok = step(initialRun(), { kind: "done", result: "42" });
  assert.equal(ok.phase, "done");
  assert.equal(ok.result, "42");
  assert.equal(ok.error, undefined);
  assert.equal(ok.endedAt, 100);
});

test("figures keep their place among the text, up to the limit", () => {
  let s = step(
    initialRun(),
    { kind: "status", phase: "running" },
    { kind: "output", stream: "stdout", text: "a" },
    { kind: "image", mime: "image/png", data: PNG },
    { kind: "output", stream: "stdout", text: "b" },
  );
  assert.deepEqual(s.chunks, [
    { stream: "stdout", text: "a" },
    { stream: "image", data: PNG },
    { stream: "stdout", text: "b" },
  ]);
  assert.equal(s.images, 1);
  for (let i = 0; i < MAX_IMAGES + 3; i++) {
    s = step(s, { kind: "image", mime: "image/png", data: PNG });
  }
  assert.equal(s.images, MAX_IMAGES);
  assert.equal(s.chunks.filter((c) => c.stream === "image").length, MAX_IMAGES);
  assert.equal(s.truncated, true);
});

test("a finished frame still prints, within the cap; nothing else moves it", () => {
  const done = step(initialRun(true), { kind: "status", phase: "running" }, { kind: "done" });
  const later = step(
    done,
    { kind: "output", stream: "stdout", text: "click\n" },
    { kind: "output", stream: "stdout", text: "0123456789" },
    { kind: "done", result: "late" },
    { kind: "image", mime: "image/png", data: PNG },
  );
  assert.equal(later.phase, "done");
  assert.deepEqual(later.chunks, [{ stream: "stdout", text: "click\n0123" }]);
  assert.equal(later.truncated, true);
  assert.equal(later.result, undefined);
  // A frame that was stopped is gone: nothing it sent late is shown.
  const stopped = step(initialRun(true), { kind: "stop" });
  assert.equal(step(stopped, { kind: "output", stream: "stdout", text: "x" }), stopped);
});

test("once running, a status from the code cannot restart the clock", () => {
  const running = reduceRun(initialRun(), { kind: "status", phase: "running" }, 100, 10);
  const later = reduceRun(running, { kind: "status", phase: "running" }, 900, 10);
  assert.equal(later.startedAt, 100);
  const loading = reduceRun(running, { kind: "status", phase: "loading", detail: "x" }, 900, 10);
  assert.equal(loading.phase, "running");
  assert.equal(loading.detail, undefined);
});

test("a run that ended never moves again", () => {
  for (const end of [
    { kind: "stop" } as const,
    { kind: "timeout" } as const,
    { kind: "done" } as const,
    { kind: "fail", error: "x" } as const,
  ]) {
    const ended = step(initialRun(), end);
    const after = step(
      ended,
      { kind: "output", stream: "stdout", text: "late" },
      { kind: "done", result: "late" },
      { kind: "status", phase: "running" },
    );
    assert.equal(after, ended, end.kind);
  }
  assert.equal(step(initialRun(), { kind: "timeout" }).phase, "timeout");
  assert.equal(step(initialRun(), { kind: "stop" }).phase, "stopped");
});
