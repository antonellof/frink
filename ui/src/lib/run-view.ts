// How a runnable code block lays itself out, the pure half.
//
// `screens/chat/run-code-block.tsx` renders a runnable block as a card:
// the header (language, the Code / Preview tabs once a frame run exists,
// Copy), the code, the run bar (Run or Preview, Stop, the status line,
// Expand, Clear) and the output. What the card shows in which state is
// decided here, where it can be tested without a browser.

import { fmtMs } from "./format.ts";
import {
  RUN_TIMEOUT_MS,
  runTarget,
  type RunLanguage,
  type RunPhase,
  type RunState,
} from "./run-code.ts";

/** The button that starts a run, by language. */
export const RUN_VERB: Record<RunLanguage, string> = {
  javascript: "Run",
  python: "Run",
  html: "Preview",
};

/**
 * Whether the block offers Code / Preview tabs once it has run: it does
 * when the run's output is a page (HTML, or JavaScript that names the
 * page), where the page is the point and the code is the means.
 */
export function offersTabs(language: RunLanguage, code: string): boolean {
  return runTarget(language, code) === "frame";
}

/** Lines of code past which a block with a visual result folds its code. */
export const COLLAPSE_LINES = 12;

/** Lines in `code`, ignoring one trailing newline. */
export function lineCount(code: string): number {
  if (code === "") return 0;
  const body = code.endsWith("\n") ? code.slice(0, -1) : code;
  return body.split("\n").length;
}

/** The run drew something: a frame, or at least one figure. */
export function hasVisualOutput(s: RunState | null): boolean {
  return s !== null && (s.frame || s.images > 0);
}

/**
 * Whether the code is folded to its first lines, behind "Show code".
 *
 * Only when the run drew something (a frame or a figure), so the result
 * is what the reader came for, and only for code longer than
 * `COLLAPSE_LINES`. A reader's own choice (`userOpen`, set by Show code
 * or Hide code) always wins.
 */
export function codeCollapsed(
  code: string,
  s: RunState | null,
  userOpen: boolean | null,
): boolean {
  if (userOpen !== null) return !userOpen;
  return hasVisualOutput(s) && lineCount(code) > COLLAPSE_LINES;
}

/** How the status line looks: a spinner, plain, or the error colour. */
export type StatusTone = "busy" | "ok" | "error" | "muted";

export function statusTone(phase: RunPhase): StatusTone {
  switch (phase) {
    case "loading":
    case "running":
      return "busy";
    case "done":
      return "ok";
    case "failed":
    case "timeout":
      return "error";
    case "stopped":
      return "muted";
  }
}

/** The status line's text for a run of `language` in state `s`. */
export function statusText(s: RunState, language: RunLanguage): string {
  const took =
    s.startedAt !== undefined && s.endedAt !== undefined
      ? ` in ${fmtMs(s.endedAt - s.startedAt)}`
      : "";
  switch (s.phase) {
    case "loading":
      return s.detail ?? (language === "python" ? "Loading Python" : "Starting");
    case "running":
      return "Running";
    case "done":
      return language === "html" ? `Loaded${took}` : `Finished${took}`;
    case "failed":
      return took ? `Failed${took}` : "Failed";
    case "stopped":
      return "Stopped";
    case "timeout":
      return s.startedAt !== undefined
        ? `Stopped after ${RUN_TIMEOUT_MS / 1000} s, the time limit`
        : "Gave up loading the runtime";
  }
}
