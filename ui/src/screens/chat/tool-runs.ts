// Runs what a model calls: nothing before the reader has said yes, unless
// they said "always" to that tool before.

import { prefs } from "@/lib/prefs";
import { runTarget, type RunAction, type RunLanguage } from "@/lib/run-code";
import { within, type McpResult } from "@/lib/mcp";
import { mcp, toolKey, wireName } from "@/lib/mcp-servers";
import { setTool, toolChoice } from "@/lib/tool-choice";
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

/** A tool of this answer: what the model sees, and how it is run. */
export type Offered = {
  definition: ToolDefinition;
  /** What "always" is remembered under. */
  key: string;
  builtIn?: BuiltIn;
  /** On an MCP server. Neither this nor `builtIn` is answered by hand. */
  remote?: { server: string; run: (args: Record<string, unknown>, signal: AbortSignal) => Promise<McpResult> };
};

/** What a request offers the model. A call is run from the list its request
 * had, so nothing that changes meanwhile can take a tool's name. */
export function offeredTools(): Offered[] {
  const { on } = toolChoice();
  const tools: Offered[] = [
    ...BUILT_IN.map((builtIn): Offered => ({
      definition: { type: "function", function: DEFINITIONS[builtIn.name] },
      key: builtIn.name,
      builtIn,
    })),
    ...ownTools().map((definition): Offered => ({ definition, key: definition.function.name })),
  ].filter((t) => on.includes(t.key));
  const taken = new Set(tools.map((t) => t.definition.function.name));
  const { servers, status } = mcp();
  for (const server of servers) {
    const now = status.get(server.id);
    if (!server.on || now?.state !== "ready") continue;
    for (const tool of now.tools) {
      if (server.off.includes(tool.name)) continue;
      const name = wireName(tool.name, server.name, taken);
      taken.add(name);
      tools.push({
        definition: {
          type: "function",
          function: {
            name,
            ...(tool.description ? { description: tool.description } : {}),
            parameters: tool.inputSchema ?? { type: "object", properties: {} },
          },
        },
        key: toolKey(server, tool.name),
        remote: {
          server: server.name,
          run: (args, signal) => now.client.call(tool.name, args, { signal }),
        },
      });
    }
  }
  return tools;
}

/** What the reader says to a call. A result is one they typed. */
export type Decision = "once" | "always" | "refuse" | { result: string };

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

/** Takes one call from the model to its result, telling each change. Ends
 * early, without a result, when the answer is stopped. */
export async function* runCall(
  asked: ToolCall,
  offered: readonly Offered[],
  signal: AbortSignal,
): AsyncGenerator<ToolCall, void> {
  const tool = offered.find((t) => t.definition.function.name === asked.name);
  const byHand = !!tool && !tool.builtIn && !tool.remote;
  const call: ToolCall = {
    ...asked,
    ...(tool?.remote ? { from: tool.remote.server } : {}),
    ...(byHand ? { byHand } : {}),
  };
  const failed = (result: string): ToolCall => ({ ...call, state: "failed", result });
  // Only what this answer offered: a model can write any name.
  if (!tool) {
    yield failed(`There is no tool called ${call.name}.`);
    return;
  }
  const args = parseArgs(call.args);
  if ("error" in args) {
    yield failed(args.error);
    return;
  }
  const language = tool.builtIn?.code;
  const source = language ? args.value.code : null;
  if (language && typeof source !== "string") {
    yield failed('The argument "code" must be a string.');
    return;
  }
  if (byHand || !(tool.builtIn?.harmless || toolChoice().always.includes(tool.key))) {
    yield { ...call, state: "waiting" };
    const said = await decision(call.id, signal);
    if (said === null) return;
    if (said === "refuse") {
      yield { ...call, state: "refused", result: REFUSED };
      return;
    }
    if (typeof said === "object") {
      yield { ...call, state: "done", result: cutResult(said.result) };
      return;
    }
    if (said === "always") setTool("always", tool.key, true);
  }
  yield { ...call, state: "running" };
  let outcome: Outcome;
  if (language && typeof source === "string") outcome = await runCode(language, source, signal);
  else if (tool.remote) outcome = await runRemote(tool.remote, args.value, signal);
  else outcome = currentTime();
  if (signal.aborted) return;
  yield { ...call, ...outcome };
}

async function runRemote(
  remote: NonNullable<Offered["remote"]>,
  args: Record<string, unknown>,
  signal: AbortSignal,
): Promise<Outcome> {
  try {
    const { text, failed } = await within(prefs().mcpSeconds, signal, (limited) => remote.run(args, limited));
    return { state: failed ? "failed" : "done", result: cutResult(text) };
  } catch (cause) {
    return { state: "failed", result: cause instanceof Error ? cause.message : String(cause) };
  }
}
