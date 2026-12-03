// The code that runs INSIDE a visible code frame, and the document that
// carries it there.
//
// A frame is an `<iframe sandbox="allow-scripts">` (the same flags as the
// hidden sandbox, so its origin is opaque too) shown under the block it
// belongs to, one per run. It renders an `html` block, or runs JavaScript
// that names the page (`runTarget` in `run-code.ts`) on its own main
// thread, so `document.createElement("canvas")` works and the canvas is
// the output. `screens/chat/code-sandbox.ts` creates it, sizes it from
// what it reports, and removes it on Stop, timeout, Clear or Run again.
//
// `frameMain` is shipped as SOURCE TEXT, like the workers in
// `sandbox-runtime.ts`, and must stay self-contained for the same
// reason. `frame-runtime.test.ts` runs it from that text in `node:vm`.

import { describeValue, SANDBOX_SOURCE, takeWithin } from "./run-code.ts";

/**
 * The frame document's Content-Security-Policy. There is no
 * `connect-src`, so `default-src 'none'` leaves the frame no network at
 * all: no fetch, no WebSocket, no image or script from a URL. Inline
 * script and eval are what running the block is; inline styles and
 * `data:`/`blob:` images and media let a page draw what it builds
 * itself.
 */
export function frameCsp(): string {
  return [
    "default-src 'none'",
    "script-src 'unsafe-inline' 'unsafe-eval'",
    "style-src 'unsafe-inline'",
    "img-src data: blob:",
    "media-src data: blob:",
    "font-src data:",
    "base-uri 'none'",
    "form-action 'none'",
  ].join("; ");
}

type Msg = Record<string, unknown>;

interface FrameConfig {
  source: string;
  id: string;
  /** JavaScript to run once the body exists, or null for an HTML page
   * whose scripts are in the document already. */
  code: string | null;
  cap: number;
}

/**
 * The frame's first script, run before anything of the block's. It
 * captures the console and uncaught errors, reports the frame's height
 * so the page can size it, and says when the block is done: for
 * JavaScript, once the code returned and its promise settled; for HTML,
 * at the `load` event. The frame stays live after that, so a timer or a
 * click can still print.
 */
export function frameMain(
  cfg: FrameConfig,
  take: typeof takeWithin,
  describe: typeof describeValue,
): void {
  // Captured before any code of the block runs, which could replace them.
  const P = parent;
  const setT = setTimeout;
  const indirectEval = eval;
  const send = (m: Msg) => P.postMessage({ source: cfg.source, id: cfg.id, ...m }, "*");
  let used = 0;
  let cut = false;
  const emit = (stream: "stdout" | "stderr", text: string) => {
    if (cut || text === "") return;
    const kept = take(used, text, cfg.cap);
    used += kept.length;
    if (kept) send({ kind: "output", stream, text: kept });
    if (kept.length < text.length) cut = true;
  };
  const line = (args: unknown[]) =>
    args.map((a) => (typeof a === "string" ? a : describe(a))).join(" ") + "\n";
  const con = console as unknown as Record<string, (...a: unknown[]) => void>;
  for (const k of ["log", "info", "debug", "trace", "table", "dir"]) {
    con[k] = (...a: unknown[]) => emit("stdout", line(a));
  }
  for (const k of ["warn", "error"]) {
    con[k] = (...a: unknown[]) => emit("stderr", line(a));
  }
  const errorText = (e: unknown) =>
    e instanceof Error ? `${e.name}: ${e.message}` : `Uncaught ${describe(e)}`;
  addEventListener("error", (e: ErrorEvent) => {
    e.preventDefault();
    const text =
      e.error instanceof Error ? `Uncaught ${errorText(e.error)}` : e.message || "Uncaught error";
    emit("stderr", `${text}\n`);
  });
  addEventListener("unhandledrejection", (e: PromiseRejectionEvent) => {
    e.preventDefault();
    emit("stderr", `Uncaught (in promise) ${errorText(e.reason)}\n`);
  });

  // The height the page should give the frame: 0 while the body shows
  // nothing (JavaScript that only logs), else the document's full height.
  let lastHeight = -1;
  const measure = () => {
    const b = document.body;
    const shown =
      b !== null &&
      (b.querySelector(":not(script):not(style)") !== null ||
        (b.textContent ?? "").trim() !== "");
    const height = shown ? Math.ceil(document.documentElement.scrollHeight) : 0;
    if (height === lastHeight) return;
    lastHeight = height;
    send({ kind: "size", height });
  };
  let queued = false;
  const remeasure = () => {
    if (queued) return;
    queued = true;
    setT(() => {
      queued = false;
      measure();
    }, 50);
  };
  const watch = () => {
    if (typeof ResizeObserver === "function") {
      const ro = new ResizeObserver(remeasure);
      ro.observe(document.documentElement);
      if (document.body) ro.observe(document.body);
    }
    if (typeof MutationObserver === "function" && document.body) {
      new MutationObserver(remeasure).observe(document.body, {
        childList: true,
        subtree: true,
        attributes: true,
      });
    }
    measure();
  };
  const finish = (outcome: Msg) => {
    // One macrotask later, so microtasks the code queued still land.
    setT(() => {
      measure();
      send({ kind: "done", ...outcome });
    }, 0);
  };

  const run = async () => {
    watch();
    const code = cfg.code ?? "";
    let outcome: Msg;
    try {
      let value: unknown;
      try {
        // Indirect eval: global scope, and the completion value of the
        // script is the value of its last expression statement.
        value = indirectEval(code);
      } catch (err) {
        // Top-level `await` is a SyntaxError in a script; run it as an
        // async function body instead, with no completion value.
        if (!(err instanceof SyntaxError) || !/\bawait\b/.test(code)) throw err;
        const AsyncFunction = (async () => {}).constructor as new (
          body: string,
        ) => () => Promise<unknown>;
        value = await new AsyncFunction(code)();
      }
      if (
        value !== null &&
        (typeof value === "object" || typeof value === "function") &&
        typeof (value as { then?: unknown }).then === "function"
      ) {
        value = await value;
      }
      outcome = value === undefined ? {} : { result: describe(value) };
    } catch (err) {
      outcome = { error: errorText(err) };
    }
    finish(outcome);
  };

  if (cfg.code === null) {
    addEventListener("DOMContentLoaded", watch);
    addEventListener("load", () => finish({}));
  } else if (document.readyState === "loading") {
    addEventListener("DOMContentLoaded", () => void run());
  } else {
    void run();
  }
}

/** A value as a JS literal that is safe inside an HTML `<script>`. */
function scriptLiteral(v: unknown): string {
  return JSON.stringify(v).replace(/</g, "\\u003c");
}

/**
 * The frame's whole document. For HTML the block's text follows the
 * frame's own head unchanged: a full document's `<html>`, `<head>` and
 * `<body>` tags merge into the ones already open, and a fragment starts
 * the body. Either way the policy and `frameMain` come first.
 */
export function frameDocument(
  id: string,
  language: "javascript" | "html",
  code: string,
  cap: number,
): string {
  const cfg: FrameConfig = {
    source: SANDBOX_SOURCE,
    id,
    code: language === "javascript" ? code : null,
    cap,
  };
  const script = `(${frameMain.toString()})(${scriptLiteral(cfg)},(${takeWithin.toString()}),(${describeValue.toString()}));`;
  if (/<\/script/i.test(script)) throw new Error("frame script cannot be inlined");
  const csp = frameCsp().replace(/&/g, "&amp;").replace(/"/g, "&quot;");
  const head =
    `<!doctype html><html><head><meta charset="utf-8">` +
    `<meta http-equiv="Content-Security-Policy" content="${csp}">` +
    `<style>:root{background:#fff;color:#111;font-family:system-ui,sans-serif}</style>` +
    `<script>${script}</script>`;
  return language === "html" ? head + code : `${head}</head><body></body></html>`;
}
