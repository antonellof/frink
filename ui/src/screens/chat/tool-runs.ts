// Runs what a model calls: nothing before the reader has said yes, unless
// they said "always" to that tool before.

import { prefs } from "@/lib/prefs";
import { runTarget, type RunAction, type RunLanguage } from "@/lib/run-code";
import { toolChoice } from "@/lib/tool-choice";
import {
  cutResult,
  parseArgs,
  parseToolsJson,
  REFUSED,
  type ToolCall,
  type ToolDefinition,
} from "@/lib/tools";

/** Rounds of calls in one answer. A model that wants more is going round
 * in circles, and is asked to answer. */
export const MOST_ROUNDS = 20;

export type BuiltIn = {
  name: string;
  label: string;
  about: string;
  /** It reads nothing of the reader's and changes nothing. */
  harmless?: boolean;
  /** The argument shown as code. */
  code?: RunLanguage;
};

export const BUILT_IN: readonly BuiltIn[] = [
  {
    name: "current_time",
    label: "Date and time",
    about: "Tells the model the time and the time zone here",
    harmless: true,
  },
  {
    name: "run_javascript",
    label: "Run JavaScript",
    about: "Runs code in a sandbox in this browser, without the network",
    code: "javascript",
  },
  {
    name: "run_python",
    label: "Run Python",
    about: "The same for Python. The first run downloads it, about 13 MB",
    code: "python",
  },
];

const code = (language: string, how: string): ToolDefinition["function"]["parameters"] => ({
  type: "object",
  properties: { code: { type: "string", description: `The ${language} code. ${how}` } },
  required: ["code"],
});

const DEFINITIONS: Record<string, ToolDefinition["function"]> = {
  current_time: {
    name: "current_time",
    description: "The current date and time, with the user's time zone.",
    parameters: { type: "object", properties: {} },
  },
  run_javascript: {
    name: "run_javascript",
    description:
      "Runs JavaScript in a sandbox and returns what it prints and its last value. It has no network, files or page, and stops after 10 seconds.",
    parameters: code("JavaScript", "Use console.log to print."),
  },
  run_python: {
    name: "run_python",
    description:
      "Runs Python in a sandbox and returns what it prints and its last value. It has no network or files, and stops after 10 seconds.",
    parameters: code("Python", "Use print to print."),
  },
};

/** The reader's own tools, which they answer by hand. */
export const ownTools = () =>
  parseToolsJson(
    prefs().toolsJson,
    BUILT_IN.map((t) => t.name),
  ).tools;

/** What a request offers the model. */
export function offeredTools(): ToolDefinition[] {
  const { on } = toolChoice();
  return [
    ...BUILT_IN.map((t): ToolDefinition => ({ type: "function", function: DEFINITIONS[t.name] })),
    ...ownTools(),
  ].filter((t) => on.includes(t.function.name));
}

/** `true` and `false` are the reader's word; a text is the result itself. */
export type Decision = boolean | string;

const waiting = new Map<string, (decision: Decision) => void>();

/** What the reader pressed under a call. */
export const decide = (id: string, decision: Decision) => waiting.get(id)?.(decision);

function decision(id: string, signal: AbortSignal): Promise<Decision | null> {
  return new Promise((resolve) => {
    const end = (d: Decision | null) => {
      waiting.delete(id);
      signal.removeEventListener("abort", stop);
      resolve(d);
    };
    const stop = () => end(null);
    if (signal.aborted) return resolve(null);
    waiting.set(id, end);
    signal.addEventListener("abort", stop);
  });
}

type Outcome = { state: "done" | "failed"; result: string };

/** Runs code where a Run button would, and collects what it says. */
async function runCode(language: RunLanguage, source: string, signal: AbortSignal): Promise<Outcome> {
  if (runTarget(language, source) === "frame")
    return {
      state: "failed",
      result: "There is no page here: code cannot use document or window. Print the result instead.",
    };
  const { startRun } = await import("@/screens/chat/code-sandbox");
  return new Promise((resolve) => {
    let said = "";
    const end = (state: Outcome["state"], last: string) =>
      resolve({ state, result: cutResult([said.trimEnd(), last].filter(Boolean).join("\n") || "(no output)") });
    const hear = (a: RunAction) => {
      if (a.kind === "output") said += a.text;
      else if (a.kind === "done") end(a.error ? "failed" : "done", a.error ?? a.result ?? "");
      else if (a.kind === "fail") end("failed", a.error);
      else if (a.kind === "timeout") end("failed", "The code took too long and was stopped.");
      else if (a.kind === "stop") end("failed", "The code was stopped.");
    };
    const handle = startRun(language, source, hear);
    if (signal.aborted) handle.stop();
    signal.addEventListener("abort", () => handle.stop(), { once: true });
  });
}

function currentTime(): Outcome {
  const now = new Date();
  const zone = Intl.DateTimeFormat().resolvedOptions().timeZone;
  return {
    state: "done",
    result: JSON.stringify({
      local: now.toLocaleString("en-GB", { dateStyle: "full", timeStyle: "long" }),
      utc: now.toISOString(),
      time_zone: zone,
    }),
  };
}

/** Whether the call may run before anyone looks at it. */
function mayRun(name: string): boolean {
  const tool = BUILT_IN.find((t) => t.name === name);
  return !!tool && (!!tool.harmless || toolChoice().always.includes(name));
}

/** Takes one call from the model to its result, telling each change. Ends
 * early, without a result, when the answer is stopped. */
export async function* runCall(call: ToolCall, signal: AbortSignal): AsyncGenerator<ToolCall, void> {
  const failed = (result: string): ToolCall => ({ ...call, state: "failed", result });
  // Only what this chat offered: a model can write any name.
  if (!offeredTools().some((t) => t.function.name === call.name)) {
    yield failed(`There is no tool called ${call.name}.`);
    return;
  }
  const args = parseArgs(call.args);
  if ("error" in args) {
    yield failed(args.error);
    return;
  }
  const tool = BUILT_IN.find((t) => t.name === call.name);
  const source = tool?.code ? args.value.code : null;
  if (tool?.code && typeof source !== "string") {
    yield failed('The argument "code" must be a string.');
    return;
  }
  if (!mayRun(call.name)) {
    yield { ...call, state: "waiting" };
    const said = await decision(call.id, signal);
    if (said === null) return;
    if (said === false) {
      yield { ...call, state: "refused", result: REFUSED };
      return;
    }
    if (typeof said === "string") {
      yield { ...call, state: "done", result: cutResult(said) };
      return;
    }
  }
  yield { ...call, state: "running" };
  const outcome =
    tool?.code && typeof source === "string"
      ? await runCode(tool.code, source, signal)
      : tool?.name === "current_time"
        ? currentTime()
        : null;
  if (signal.aborted) return;
  yield outcome ? { ...call, ...outcome } : failed("This tool has no way to run here.");
}
