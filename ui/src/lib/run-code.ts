// Running a model's code block, the pure half.
//
// A fenced `js` or `python` block in an answer gets a Run button, and an
// `html` block a Preview button. The code is model output, so it is
// untrusted, and it runs in the browser only, always inside an
// `<iframe sandbox="allow-scripts">` with an opaque origin and its own
// Content-Security-Policy, so it can reach neither this app's DOM,
// storage and API key, nor the network beyond the pinned Pyodide files.
//
// There are two places code runs (`runTarget` picks one):
//
// - a Web Worker, started by one hidden iframe shared by every block:
//   Python, and JavaScript that never names the page (`document`,
//   `window`, ...). Stop and the timeout terminate the worker, which
//   works whatever the code is doing. `sandbox-runtime.ts`.
// - a visible iframe of its own, shown under the block: HTML, and
//   JavaScript that names the page. The code runs on that frame's main
//   thread, so it can draw on a canvas, and the frame is the output.
//   Stop and the timeout remove the frame. `frame-runtime.ts`.
//
// `screens/chat/code-sandbox.ts` owns both kinds of iframe.
//
// This file is what both halves agree on and what can be tested without
// a browser: which fences are runnable, the output cap, the message
// protocol and the run state a block renders.
//
// Two functions here, `takeWithin` and `describeValue`, are ALSO
// shipped into the worker as source text (`Function.prototype.toString`)
// so the cap the worker enforces and the cap the page enforces are one
// function, not two that drift. They must stay self-contained: no
// reference to anything outside their own body but standard globals.

export type RunLanguage = "javascript" | "python" | "html";

/** Fence info strings that get a Run button, lower-cased. */
const ALIASES: Record<string, RunLanguage> = {
  js: "javascript",
  javascript: "javascript",
  mjs: "javascript",
  py: "python",
  python: "python",
  python3: "python",
  html: "html",
  htm: "html",
};

/** The runtime a fence's language names, or null if it is not runnable. */
export function runnableLanguage(
  lang: string | null | undefined,
): RunLanguage | null {
  if (typeof lang !== "string") return null;
  const key = lang.trim().toLowerCase();
  // `hasOwn`, so a fence called `constructor` or `__proto__` is text.
  return Object.hasOwn(ALIASES, key) ? ALIASES[key] : null;
}

/** Where a run happens: a worker, or a visible frame of its own. */
export type RunTarget = "worker" | "frame";

/**
 * Names that exist only on a page, not in a worker. JavaScript that
 * names one runs in a visible frame, where they exist and what it draws
 * can be seen. The rule is textual and errs toward the frame: a frame
 * runs pure code just as well, it only cannot be stopped as reliably
 * (see README, "The sandbox").
 */
const PAGE_GLOBALS =
  /\b(?:document|window|requestAnimationFrame|customElements|getComputedStyle|HTML[A-Za-z]*Element|SVG[A-Za-z]*Element|Image|Audio)\b/;

/** Where `code` in `language` runs. */
export function runTarget(language: RunLanguage, code: string): RunTarget {
  if (language === "html") return "frame";
  if (language === "javascript" && PAGE_GLOBALS.test(code)) return "frame";
  return "worker";
}

/** Tallest a frame's output grows, in CSS pixels; past it, it scrolls. */
export const FRAME_MAX_HEIGHT = 480;

/** A frame's height as reported by its document, bounded. */
export function frameHeight(reported: number): number {
  if (!Number.isFinite(reported) || reported <= 0) return 0;
  return Math.min(Math.ceil(reported), FRAME_MAX_HEIGHT);
}

/** Figures one run may show (a Python `plt.show()` each). */
export const MAX_IMAGES = 16;

/** Largest figure, as base64 characters (3 MiB of PNG). */
export const IMAGE_MAX_CHARS = 4 * 1024 * 1024;

/**
 * Whether `data` is base64 of a PNG no larger than the limit. Only PNG
 * is shown, from a `data:image/png` URL in an `<img>`, where no format
 * can run script; checking the signature keeps it to what it claims.
 */
export function isPngBase64(data: string): boolean {
  return (
    data.length <= IMAGE_MAX_CHARS &&
    data.length % 4 === 0 &&
    data.startsWith("iVBORw0KGgo") &&
    /^[A-Za-z0-9+/]+={0,2}$/.test(data)
  );
}

/** How long code may run once it has started, before it is terminated. */
export const RUN_TIMEOUT_MS = 10_000;

/**
 * How long the runtime may take to load before the run is abandoned.
 * Separate from the run timeout: the first Python run downloads about
 * 13 MB, which says nothing about how long the code itself may run.
 */
export const LOAD_TIMEOUT_MS = 120_000;

/**
 * Captured output per run, in UTF-16 code units, across stdout, stderr,
 * the result and the error together. A `while True: print(...)` fills it
 * in milliseconds; past it the block says the output was truncated.
 */
export const OUTPUT_CAP_CHARS = 64 * 1024;

/**
 * The prefix of `text` that fits in a buffer of `cap` units of which
 * `used` are taken. Never splits a surrogate pair.
 *
 * SELF-CONTAINED: shipped into the worker as source.
 */
export function takeWithin(used: number, text: string, cap: number): string {
  const room = cap - used;
  if (room <= 0) return "";
  if (text.length <= room) return text;
  let end = room;
  const last = text.charCodeAt(end - 1);
  if (last >= 0xd800 && last <= 0xdbff) end -= 1;
  return text.slice(0, end);
}

/**
 * A JavaScript value as a console would show it, without ever throwing:
 * a getter that throws or a Proxy that refuses still yields a string.
 *
 * SELF-CONTAINED: shipped into the worker as source.
 */
export function describeValue(value: unknown): string {
  const MAX_ITEMS = 100;
  const MAX_DEPTH = 4;
  const onPath = new Set<object>();
  const key = (k: string) =>
    /^[A-Za-z_$][\w$]*$/.test(k) ? k : JSON.stringify(k);
  const more = (n: number) => (n > MAX_ITEMS ? [`... ${n - MAX_ITEMS} more`] : []);
  const walk = (v: unknown, depth: number): string => {
    if (v === undefined) return "undefined";
    if (v === null) return "null";
    switch (typeof v) {
      case "string":
        return JSON.stringify(v);
      case "number":
        return Object.is(v, -0) ? "-0" : String(v);
      case "bigint":
        return `${v}n`;
      case "boolean":
        return String(v);
      case "symbol":
        return v.toString();
      case "function":
        return `[Function ${v.name || "(anonymous)"}]`;
    }
    const o = v as object;
    if (o instanceof Error) return `${o.name}: ${o.message}`;
    if (o instanceof Date)
      return Number.isNaN(o.getTime()) ? "Invalid Date" : o.toISOString();
    if (o instanceof RegExp) return String(o);
    if (onPath.has(o)) return "[Circular]";
    if (depth >= MAX_DEPTH) return Array.isArray(o) ? "[Array]" : "[Object]";
    onPath.add(o);
    try {
      if (Array.isArray(o)) {
        const items = o.slice(0, MAX_ITEMS).map((x) => walk(x, depth + 1));
        return `[${items.concat(more(o.length)).join(", ")}]`;
      }
      if (o instanceof Map) {
        const items = [...o]
          .slice(0, MAX_ITEMS)
          .map(([k, x]) => `${walk(k, depth + 1)} => ${walk(x, depth + 1)}`);
        return `Map(${o.size}) {${items.concat(more(o.size)).join(", ")}}`;
      }
      if (o instanceof Set) {
        const items = [...o].slice(0, MAX_ITEMS).map((x) => walk(x, depth + 1));
        return `Set(${o.size}) {${items.concat(more(o.size)).join(", ")}}`;
      }
      const keys = Object.keys(o);
      const record = o as Record<string, unknown>;
      const items = keys
        .slice(0, MAX_ITEMS)
        .map((k) => `${key(k)}: ${walk(record[k], depth + 1)}`);
      const ctor = Object.getPrototypeOf(o)?.constructor?.name;
      const prefix = ctor && ctor !== "Object" ? `${ctor} ` : "";
      return `${prefix}{${items.concat(more(keys.length)).join(", ")}}`;
    } finally {
      onPath.delete(o);
    }
  };
  try {
    return walk(value, 0);
  } catch {
    return "[unprintable value]";
  }
}

/**
 * Where Pyodide is fetched from, normalised, or null when `raw` cannot
 * be put in a Content-Security-Policy source list as one path: it must
 * be an http(s) URL with no query, fragment or credentials, and none of
 * the characters a CSP header uses as delimiters.
 */
export function normalizeIndexUrl(raw: string | null | undefined): string | null {
  if (typeof raw !== "string" || raw.trim() === "") return null;
  let url: URL;
  try {
    url = new URL(raw.trim());
  } catch {
    return null;
  }
  if (url.protocol !== "https:" && url.protocol !== "http:") return null;
  if (url.username || url.password || url.search || url.hash) return null;
  const href = url.href.endsWith("/") ? url.href : `${url.href}/`;
  if (/[\s;,'"<>\\]/.test(href)) return null;
  return href;
}

// ---------------------------------------------------------------------------
// The wire between the page and the sandbox.

/** Tag on every message the sandbox posts to the page. */
export const SANDBOX_SOURCE = "frink-sandbox";

export type SandboxEvent =
  | { kind: "ready" }
  | { kind: "size"; id: string; height: number }
  | { kind: "image"; id: string; mime: "image/png"; data: string }
  | { kind: "status"; id: string; phase: "loading" | "running"; detail?: string }
  | { kind: "output"; id: string; stream: "stdout" | "stderr"; text: string }
  | { kind: "done"; id: string; result?: string; error?: string };

const isStr = (v: unknown): v is string => typeof v === "string";

/**
 * A message from the sandbox, or null for anything else.
 *
 * Everything the sandbox says is shaped by untrusted code, so nothing is
 * taken on trust: unknown kinds, missing ids and non-string payloads are
 * dropped rather than rendered.
 */
export function parseSandboxEvent(data: unknown): SandboxEvent | null {
  if (typeof data !== "object" || data === null) return null;
  const m = data as Record<string, unknown>;
  if (m.source !== SANDBOX_SOURCE) return null;
  if (m.kind === "ready") return { kind: "ready" };
  if (!isStr(m.id) || m.id === "") return null;
  const id = m.id;
  switch (m.kind) {
    case "status":
      if (m.phase !== "loading" && m.phase !== "running") return null;
      return isStr(m.detail)
        ? { kind: "status", id, phase: m.phase, detail: m.detail }
        : { kind: "status", id, phase: m.phase };
    case "size":
      if (typeof m.height !== "number" || !Number.isFinite(m.height)) return null;
      return { kind: "size", id, height: m.height };
    case "image":
      if (m.mime !== "image/png" || !isStr(m.data) || !isPngBase64(m.data)) return null;
      return { kind: "image", id, mime: "image/png", data: m.data };
    case "output":
      if (m.stream !== "stdout" && m.stream !== "stderr") return null;
      if (!isStr(m.text)) return null;
      return { kind: "output", id, stream: m.stream, text: m.text };
    case "done": {
      const ev: SandboxEvent = { kind: "done", id };
      if (isStr(m.result)) ev.result = m.result;
      if (isStr(m.error)) ev.error = m.error;
      return ev;
    }
    default:
      return null;
  }
}

/** What the page tells the sandbox. */
export type SandboxCommand =
  | { type: "run"; id: string; language: RunLanguage; code: string; cap: number }
  | { type: "stop"; id: string };

// ---------------------------------------------------------------------------
// One block's run, as the page renders it.

export type RunPhase =
  | "loading"
  | "running"
  | "done"
  | "failed"
  | "stopped"
  | "timeout";

export type OutputChunk =
  | { stream: "stdout" | "stderr"; text: string }
  /** A figure: base64 PNG that passed `isPngBase64`. */
  | { stream: "image"; data: string };

export interface RunState {
  phase: RunPhase;
  /** Status line while loading ("Loading numpy"), from the runtime. */
  detail?: string;
  chunks: OutputChunk[];
  result?: string;
  error?: string;
  /** Units of OUTPUT_CAP_CHARS spent so far. */
  used: number;
  /** Figures shown so far, at most MAX_IMAGES. */
  images: number;
  /**
   * The run has a visible frame. Its page lives on after the code
   * returns, so console output from a timer or a click still arrives
   * and is shown, within the same cap.
   */
  frame: boolean;
  truncated: boolean;
  /** When the code started running, and when the run ended. */
  startedAt?: number;
  endedAt?: number;
}

export type RunAction =
  | Omit<Extract<SandboxEvent, { kind: "status" }>, "id">
  | Omit<Extract<SandboxEvent, { kind: "output" }>, "id">
  | Omit<Extract<SandboxEvent, { kind: "image" }>, "id">
  | Omit<Extract<SandboxEvent, { kind: "done" }>, "id">
  | { kind: "stop" }
  | { kind: "timeout" }
  | { kind: "fail"; error: string };

export function initialRun(frame = false): RunState {
  return { phase: "loading", chunks: [], used: 0, images: 0, frame, truncated: false };
}

export function isActive(phase: RunPhase): boolean {
  return phase === "loading" || phase === "running";
}

/**
 * The next state of a run. Once a run has ended, nothing moves it: a
 * late message from a worker that was being terminated is dropped. The
 * one exception is output from a frame whose code finished: its page is
 * still live, and what it prints later is appended, under the same cap.
 */
export function reduceRun(
  s: RunState,
  a: RunAction,
  now: number,
  cap: number = OUTPUT_CAP_CHARS,
): RunState {
  const lateOutput = s.frame && s.phase === "done" && a.kind === "output";
  if (!isActive(s.phase) && !lateOutput) return s;
  // Spend the cap on `text`, recording whether any of it was cut.
  const spend = (text: string, used: number) => {
    const kept = takeWithin(used, text, cap);
    return { kept, used: used + kept.length, cut: kept.length < text.length };
  };
  switch (a.kind) {
    case "status":
      // The code can post statuses too; once running, none moves the run.
      if (s.phase === "running") return s;
      if (a.phase === "running") {
        return { ...s, phase: "running", detail: undefined, startedAt: now };
      }
      return { ...s, detail: a.detail };
    case "output": {
      if (s.truncated) return s;
      const { kept, used, cut } = spend(a.text, s.used);
      const chunks = s.chunks.slice();
      const last = chunks[chunks.length - 1];
      if (kept !== "" && last !== undefined && last.stream !== "image" && last.stream === a.stream) {
        chunks[chunks.length - 1] = { stream: a.stream, text: last.text + kept };
      } else if (kept !== "") {
        chunks.push({ stream: a.stream, text: kept });
      }
      return { ...s, chunks, used, truncated: cut };
    }
    case "image": {
      if (s.images >= MAX_IMAGES) return { ...s, truncated: true };
      const chunks = s.chunks.concat({ stream: "image", data: a.data });
      return { ...s, chunks, images: s.images + 1 };
    }
    case "done": {
      let { used, truncated } = s;
      const next: RunState = { ...s, endedAt: now };
      if (a.result !== undefined) {
        const r = spend(a.result, used);
        used = r.used;
        truncated ||= r.cut;
        next.result = r.kept;
      }
      if (a.error !== undefined) {
        // An error is always shown, even past the cap: it is the one
        // line that says why the run ended. It is still bounded.
        next.error = takeWithin(0, a.error, Math.max(cap - used, 4096));
        truncated ||= next.error.length < a.error.length;
      }
      next.phase = a.error !== undefined ? "failed" : "done";
      next.used = used;
      next.truncated = truncated;
      return next;
    }
    case "fail":
      return { ...s, phase: "failed", error: a.error, endedAt: now };
    case "stop":
      return { ...s, phase: "stopped", endedAt: now };
    case "timeout":
      return { ...s, phase: "timeout", endedAt: now };
  }
}
