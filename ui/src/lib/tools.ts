// Tools: what a model may ask Studio to do, and the record of what it did.
//
// An answer that used tools is still one message. Its earlier rounds, each
// with a thought, some text and the calls, are kept beside the answer under
// `STEPS_KEY`, so they are saved with the chat as they are.

import type { ChatMessage } from "./api.ts";

export const STEPS_KEY = "steps";

/** A function, as a request describes it. */
export type ToolDefinition = {
  type: "function";
  function: { name: string; description?: string; parameters?: Record<string, unknown> };
};

/** `waiting` for a yes; then `running`; then one of the other three. */
export type CallState = "waiting" | "running" | "done" | "failed" | "refused";

export type ToolCall = {
  id: string;
  name: string;
  /** The arguments as the model wrote them: JSON, if it did well. */
  args: string;
  state: CallState;
  result?: string;
  /** The server the tool is on, for one that is. */
  from?: string;
  /** The reader answers it. */
  byHand?: boolean;
};

/** One round that ended in calls. */
export type ToolStep = { thought: string; text: string; calls: ToolCall[] };

/** One piece of a call on a stream. */
export type CallDelta = {
  index?: number;
  function?: { name?: string; arguments?: string };
};

/** Adds what a chunk brought to the calls so far. */
export function addCallDeltas(
  calls: readonly { name: string; args: string }[],
  deltas: readonly CallDelta[],
): { name: string; args: string }[] {
  const next = calls.map((c) => ({ ...c }));
  for (const d of deltas) {
    const at = d.index ?? 0;
    // A gap would be a call without a name.
    if (at > next.length) continue;
    next[at] ??= { name: "", args: "" };
    next[at].name += d.function?.name ?? "";
    next[at].args += d.function?.arguments ?? "";
  }
  return next;
}

/** Nine letters and digits, which every template accepts. The server's own
 * ids start again with each answer. */
export function callId(): string {
  const bytes = crypto.getRandomValues(new Uint8Array(9));
  return [...bytes].map((b) => (b % 36).toString(36)).join("");
}

/** The most of a result that is sent and kept. */
export const RESULT_CHARS = 20_000;

export function cutResult(text: string): string {
  return text.length <= RESULT_CHARS
    ? text
    : `${text.slice(0, RESULT_CHARS)}\n[cut: ${text.length - RESULT_CHARS} more characters]`;
}

const NOT_RUN = "The call was stopped before it ran.";
export const REFUSED = "The user did not allow this call. Do not try it again unless they ask.";

/** The rounds as messages: a turn with its calls, then their results. The
 * thoughts go along while the answer they led to is still being made. */
export function stepsToWire(steps: readonly ToolStep[], thoughts: boolean): ChatMessage[] {
  return steps.flatMap((step): ChatMessage[] => [
    {
      role: "assistant",
      content: step.text,
      ...(thoughts && step.thought ? { reasoning_content: step.thought } : {}),
      tool_calls: step.calls.map((c) => ({
        id: c.id,
        type: "function",
        function: { name: c.name, arguments: c.args || "{}" },
      })),
    },
    ...step.calls.map((c) => ({
      role: "tool",
      tool_call_id: c.id,
      content: c.result ?? NOT_RUN,
    })),
  ]);
}

const STATES: readonly string[] = ["waiting", "running", "done", "failed", "refused"];
const str = (v: unknown): v is string => typeof v === "string";

/** The rounds in a message's metadata. A saved chat may come from a file
 * someone else wrote, so nothing in it is taken on trust. */
export function readSteps(custom: unknown): ToolStep[] {
  const steps = (custom as Record<string, unknown> | undefined)?.[STEPS_KEY];
  if (!Array.isArray(steps)) return [];
  return steps.flatMap((s): ToolStep[] => {
    if (!s || !Array.isArray(s.calls)) return [];
    const calls = s.calls.filter(
      (c: Partial<ToolCall> | null) =>
        c && str(c.id) && str(c.name) && str(c.args) && STATES.includes(String(c.state)) &&
        (c.result === undefined || str(c.result)) &&
        (c.from === undefined || str(c.from)),
    ) as ToolCall[];
    if (!calls.length) return [];
    return [{ thought: str(s.thought) ? s.thought : "", text: str(s.text) ? s.text : "", calls }];
  });
}

/** The arguments as an object, or why they are not one. */
export function parseArgs(args: string): { value: Record<string, unknown> } | { error: string } {
  if (!args.trim()) return { value: {} };
  try {
    const value: unknown = JSON.parse(args);
    if (value && typeof value === "object" && !Array.isArray(value))
      return { value: value as Record<string, unknown> };
    return { error: "The arguments must be a JSON object." };
  } catch (cause) {
    return { error: `The arguments are not JSON: ${(cause as Error).message}` };
  }
}

const NAME = /^[a-zA-Z0-9_-]{1,64}$/;

/** Tools of the reader's own, as a JSON list of OpenAI definitions. */
export function parseToolsJson(
  json: string,
  taken: readonly string[],
): { tools: ToolDefinition[]; error: string | null } {
  const none = (error: string | null) => ({ tools: [], error });
  if (!json.trim()) return none(null);
  let value: unknown;
  try {
    value = JSON.parse(json);
  } catch (cause) {
    return none((cause as Error).message);
  }
  if (!Array.isArray(value)) return none("It has to be a list of tools: [ … ].");
  const names = new Set(taken);
  const tools: ToolDefinition[] = [];
  for (const entry of value) {
    // The bare function is taken too: many tools print that.
    const fn = entry?.type === "function" ? entry.function : entry;
    const name = fn?.name;
    if (!str(name) || !NAME.test(name))
      return none("Each tool needs a name of letters, digits, _ and -.");
    if (names.has(name)) return none(`Two tools are called ${name}.`);
    names.add(name);
    const { description, parameters } = fn;
    tools.push({
      type: "function",
      function: {
        name,
        ...(str(description) ? { description } : {}),
        parameters:
          parameters && typeof parameters === "object"
            ? parameters
            : { type: "object", properties: {} },
      },
    });
  }
  return { tools, error: null };
}

/** Whether a call waits for the reader. */
export const isAsking = (custom: unknown): boolean =>
  readSteps(custom).at(-1)?.calls.some((c) => c.state === "waiting" || c.state === "running") ?? false;
