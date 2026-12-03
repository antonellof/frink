// The page's side of the code sandbox: the iframes code runs in.
//
// Two kinds, both `sandbox="allow-scripts"` with an opaque origin
// (`runTarget` in `lib/run-code.ts` picks which):
//
// - one hidden iframe, shared by every block, created on the first
//   worker run and never before. It starts a Web Worker per run
//   (Python, and JavaScript that never names the page).
// - a visible frame per run, handed back to the block to show under
//   its code (HTML, and JavaScript that names the page). The frame is
//   the output; removing it is how a run is stopped.
//
// This module is loaded with a dynamic `import()` on the first click,
// so neither it nor the runtimes it inlines is in the main bundle.
// Pyodide itself is not in any bundle: the Python worker fetches it,
// hash-pinned, the first time Python runs. See `lib/run-code.ts` for
// the isolation model, `lib/sandbox-runtime.ts` and
// `lib/frame-runtime.ts` for what runs inside.

import {
  frameHeight,
  LOAD_TIMEOUT_MS,
  normalizeIndexUrl,
  OUTPUT_CAP_CHARS,
  parseSandboxEvent,
  RUN_TIMEOUT_MS,
  runTarget,
  type RunAction,
  type RunLanguage,
  type SandboxCommand,
  type SandboxEvent,
} from "@/lib/run-code";
import { frameDocument } from "@/lib/frame-runtime";
import { PYODIDE_CDN_URL, SANDBOX_FLAGS, sandboxDocument } from "@/lib/sandbox-runtime";

/** Where Pyodide comes from: the pinned CDN release unless a build sets
 * `VITE_FRINK_PYODIDE_URL` to a self-hosted copy of the same release. */
function pyodideIndexUrl(): string | null {
  const configured = import.meta.env.VITE_FRINK_PYODIDE_URL as string | undefined;
  return configured ? normalizeIndexUrl(configured) : PYODIDE_CDN_URL;
}

type Listener = (a: RunAction) => void;

/** Every iframe this module created that is still live, and who hears it. */
const routes = new Map<HTMLIFrameElement, (ev: SandboxEvent) => void>();
let listening = false;

/**
 * One message listener for every iframe. A message counts only when its
 * source is the window of an iframe in `routes`, its origin is opaque,
 * and `parseSandboxEvent` accepts its shape.
 */
function listen() {
  if (listening) return;
  listening = true;
  window.addEventListener("message", (e) => {
    if (e.origin !== "null" || e.source === null) return;
    for (const [frame, on] of routes) {
      if (e.source !== frame.contentWindow) continue;
      const ev = parseSandboxEvent(e.data);
      if (ev) on(ev);
      return;
    }
  });
}

function sandboxFrame(srcdoc: string, title: string): HTMLIFrameElement {
  const frame = document.createElement("iframe");
  frame.setAttribute("sandbox", SANDBOX_FLAGS);
  frame.setAttribute("referrerpolicy", "no-referrer");
  frame.title = title;
  frame.srcdoc = srcdoc;
  return frame;
}

// ---------------------------------------------------------------------------
// The hidden iframe that starts workers.

interface Sandbox {
  frame: HTMLIFrameElement;
  ready: Promise<void>;
  listeners: Map<string, Listener>;
}

let sandbox: Sandbox | null = null;

function openSandbox(indexUrl: string): Sandbox {
  if (sandbox) return sandbox;
  listen();
  const frame = sandboxFrame(sandboxDocument(indexUrl), "Code sandbox");
  frame.setAttribute("aria-hidden", "true");
  frame.tabIndex = -1;
  frame.hidden = true;

  const listeners = new Map<string, Listener>();
  let markReady = () => {};
  const ready = new Promise<void>((resolve) => (markReady = resolve));
  routes.set(frame, (ev) => {
    if (ev.kind === "ready") {
      markReady();
      return;
    }
    if (ev.kind === "size") return;
    const { id, ...action } = ev;
    listeners.get(id)?.(action);
  });
  document.body.appendChild(frame);
  sandbox = { frame, ready, listeners };
  return sandbox;
}

function send(s: Sandbox, cmd: SandboxCommand) {
  // An opaque origin cannot be named as a target, hence "*". The
  // message is the code the user chose to run, nothing secret.
  s.frame.contentWindow?.postMessage(cmd, "*");
}

let nextId = 0;

export interface RunHandle {
  /** Ends the run if it is still going, and removes its frame if any. */
  stop(): void;
  /**
   * The run's visible frame, for a frame run: the caller puts it in the
   * page once, under the block. It loads, and the run starts, when it
   * is attached. Moving it later reloads it, which ends the run.
   */
  frame?: HTMLIFrameElement;
}

/**
 * Run `code` in the sandbox, reporting every step to `onAction`.
 *
 * The run ends with exactly one of: a `done` from the runtime, `fail`,
 * `stop` (from `stop()`), or `timeout`, after which `onAction` is never
 * called again, except for output a frame prints after its code is done.
 * Loading has its own, longer timeout; the run timeout starts when the
 * code starts.
 */
export function startRun(
  language: RunLanguage,
  code: string,
  onAction: Listener,
): RunHandle {
  if (language !== "python" && runTarget(language, code) === "frame") {
    return startFrameRun(language, code, onAction);
  }
  const indexUrl = pyodideIndexUrl();
  if (!indexUrl) {
    onAction({
      kind: "fail",
      error: "VITE_FRINK_PYODIDE_URL is not a plain http(s) directory URL",
    });
    return { stop() {} };
  }
  const s = openSandbox(indexUrl);
  const id = `run-${++nextId}`;
  const clock = runClock(onAction, (a) => {
    s.listeners.delete(id);
    if (a.kind !== "done") send(s, { type: "stop", id });
  });
  s.listeners.set(id, clock.hear);
  void s.ready.then(() => {
    if (!clock.ended()) {
      send(s, { type: "run", id, language, code, cap: OUTPUT_CAP_CHARS });
    }
  });
  return { stop: () => clock.end({ kind: "stop" }) };
}

/**
 * The clock both kinds of run share: a load timeout until the code
 * starts, the run timeout after, and one end. `cleanup` runs once, when
 * the run ends, before `onAction` hears how.
 */
function runClock(onAction: Listener, cleanup: (a: RunAction) => void) {
  let ended = false;
  let running = false;
  let timer: ReturnType<typeof setTimeout> | undefined;
  const end = (a: RunAction) => {
    if (ended) return;
    ended = true;
    clearTimeout(timer);
    cleanup(a);
    onAction(a);
  };
  const arm = (ms: number) => {
    clearTimeout(timer);
    timer = setTimeout(() => end({ kind: "timeout" }), ms);
  };
  const hear = (a: RunAction) => {
    if (ended) return;
    if (a.kind === "done") {
      end(a);
      return;
    }
    if (a.kind === "status") {
      // Once. The code itself can post a "running" status, and must not
      // be able to restart its own clock by doing so.
      if (running) return;
      if (a.phase === "running") {
        running = true;
        arm(RUN_TIMEOUT_MS);
      }
    }
    onAction(a);
  };
  arm(LOAD_TIMEOUT_MS);
  return { end, hear, ended: () => ended };
}

// ---------------------------------------------------------------------------
// A visible frame per run.

function startFrameRun(
  language: "javascript" | "html",
  code: string,
  onAction: Listener,
): RunHandle {
  listen();
  const id = `run-${++nextId}`;
  const frame = sandboxFrame(
    frameDocument(id, language, code, OUTPUT_CAP_CHARS),
    language === "html" ? "HTML preview" : "Code output",
  );
  frame.className = "aui-code-frame";
  frame.style.height = "0px";

  let alive = true;
  const remove = () => {
    if (!alive) return;
    alive = false;
    routes.delete(frame);
    frame.remove();
  };
  // Stopped, timed out or failed: the frame goes, which is the only way
  // to stop code on its thread. Done: the page it drew stays.
  const clock = runClock(onAction, (a) => {
    if (a.kind !== "done") remove();
  });
  // The clock starts now, not when the frame says it is running: a
  // frame stuck in a loop on its own thread never gets to say so (its
  // messages wait for it), and a `srcdoc` frame has nothing to load.
  clock.hear({ kind: "status", phase: "running" });
  routes.set(frame, (ev) => {
    if (ev.kind === "ready" || ev.kind === "status" || ev.id !== id) return;
    if (ev.kind === "size") {
      frame.style.height = `${frameHeight(ev.height)}px`;
      return;
    }
    const { id: _id, ...action } = ev;
    if (clock.ended()) {
      if (action.kind === "output") onAction(action);
      return;
    }
    clock.hear(action);
  });
  // The first load is the frame's own document. Another one means it
  // navigated (a link, `location = ...`) or was moved and reloaded;
  // either way the page it shows is no longer the one written here, and
  // a page from elsewhere would not carry this policy, so it goes.
  let loads = 0;
  frame.addEventListener("load", () => {
    loads += 1;
    if (loads < 2 || !alive) return;
    if (!clock.ended()) {
      clock.end({ kind: "fail", error: "the frame navigated away, so it was closed" });
    } else {
      onAction({ kind: "output", stream: "stderr", text: "The frame navigated away, so it was closed.\n" });
    }
    remove();
  });
  return {
    frame,
    stop: () => {
      clock.end({ kind: "stop" });
      remove();
    },
  };
}
