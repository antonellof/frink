// What a session's events come to: the conversation, and what is open.
import type { AgentAsk } from "./agent-ask.ts";
import type { AgentState } from "./agent-sessions.ts";

export type Answer = { yes: boolean; by: string };

export type AgentEvent = { n: number; at: number } & (
  | { type: "started"; continued: boolean }
  | { type: "user" | "text" | "thought" | "notice"; text: string }
  | { type: "tool_started"; call: string; tool: string; input: string }
  | { type: "tool_ended"; call: string; output: string; failed: boolean }
  | { type: "asked"; ask: AgentAsk }
  | { type: "answered"; ask: string; yes: boolean; by: string }
  | { type: "turn_ended"; stopped: boolean }
  | { type: "ended"; reason: string; code: number | null; stderr: string }
);

export type ToolItem = {
  kind: "tool";
  key: number;
  call: string;
  tool: string;
  input: string;
  /** The question about it, and when it was asked. */
  ask: AgentAsk | null;
  askedAt: number;
  answer: Answer | null;
  output: string | null;
  failed: boolean;
};

export type Item =
  | { kind: "user" | "text" | "thought" | "notice"; key: number; text: string }
  | { kind: "ended"; key: number; reason: string; code: number | null; stderr: string }
  | ToolItem;

export type Transcript = {
  items: Item[];
  /** Before the first event the session has not begun. */
  state: AgentState | null;
};

export const EMPTY: Transcript = { items: [], state: null };

const isOpen = (item: Item): item is ToolItem & { ask: AgentAsk } =>
  item.kind === "tool" && !!item.ask && !item.answer;

/** The questions without an answer, oldest first. */
export const openAsks = (transcript: Transcript) => transcript.items.filter(isOpen);

/** An agent that ended has no question left, and ran none of them. */
const closed = (items: Item[]) =>
  items.map((item): Item => (isOpen(item) ? { ...item, answer: { yes: false, by: "ended" } } : item));

/** `transcript` and what `events` add to it. The old one stays as it is. */
export function fold(transcript: Transcript, events: readonly AgentEvent[]): Transcript {
  let items = [...transcript.items];
  let { state } = transcript;

  /** Where the turn began. A model may give the calls of two turns one id. */
  let turn = items.length;
  while (turn > 0 && items[turn - 1].kind !== "user") turn--;
  /** Changes the first item of the turn that fits. */
  const change = (fits: (item: ToolItem) => boolean, to: Partial<ToolItem>) => {
    const i = items.findIndex((item, i) => i >= turn && item.kind === "tool" && fits(item));
    if (i !== -1) items[i] = { ...(items[i] as ToolItem), ...to };
    return i !== -1;
  };

  for (const event of events) {
    const key = event.n;
    switch (event.type) {
      case "user":
        // Open ones are of a server that was killed.
        items = closed(items);
        state = state === null || state === "ended" ? "starting" : "working";
        items.push({ kind: "user", key, text: event.text });
        turn = items.length;
        break;
      case "started":
        state = "working";
        // The first item is the message this start is for.
        if (items.length > 1)
          items.push({
            kind: "notice",
            key,
            text: event.continued
              ? "The agent was started again, in the same conversation."
              : "The agent was started again. It does not know what was said before.",
          });
        break;
      case "text":
      case "thought": {
        const last = items.at(-1);
        if (last?.kind === event.type) items[items.length - 1] = { ...last, text: last.text + event.text };
        else items.push({ kind: event.type, key, text: event.text });
        break;
      }
      case "notice":
        items.push({ kind: "notice", key, text: event.text });
        break;
      case "tool_started": {
        const { call, tool, input } = event;
        items.push({ kind: "tool", key, call, tool, input, ask: null, askedAt: 0, answer: null, output: null, failed: false });
        break;
      }
      case "tool_ended": {
        const { call, output, failed } = event;
        change((item) => item.call === call && item.output === null, { output, failed });
        break;
      }
      case "asked": {
        const { ask, at: askedAt } = event;
        const waits = (item: ToolItem) => item.call === ask.call && !item.ask && item.output === null;
        if (!change(waits, { ask, askedAt }))
          items.push({
            ...{ kind: "tool", key, call: ask.call, tool: ask.tool, input: ask.input },
            ...{ ask, askedAt, answer: null, output: null, failed: false },
          });
        state = "waiting";
        break;
      }
      case "answered":
        change((item) => item.ask?.id === event.ask, { answer: { yes: event.yes, by: event.by } });
        if (!items.some(isOpen)) state = "working";
        break;
      case "turn_ended":
        items = closed(items);
        state = "idle";
        if (event.stopped) items.push({ kind: "notice", key, text: "You stopped the turn." });
        break;
      case "ended":
        items = closed(items);
        state = "ended";
        items.push({ kind: "ended", key, reason: event.reason, code: event.code, stderr: event.stderr });
        break;
      default:
        items.push({
          kind: "notice",
          key,
          text: `The server says something this page does not know: ${(event as { type: string }).type}.`,
        });
    }
  }
  return { items, state };
}

/**
 * The transcript, held to what the server's list says of the session. The
 * history of a server that was killed does not say that the agent ended, and
 * a question in it would seem open for ever. A list asked for before the last
 * event came says nothing of it.
 */
export function heldTo(
  transcript: Transcript,
  heardAt: number,
  listed: { state: AgentState; askedAt: number } | null,
): Transcript {
  const over = listed?.state === "ended" && listed.askedAt > heardAt && transcript.state !== "ended";
  return over ? { items: closed(transcript.items), state: "ended" } : transcript;
}
