// A summary in place of a chat's older turns.
//
// The store only appends, so nothing is removed: the summary is one more
// answer, marked, and what is above it stops being sent, but for the last
// exchanges. Deleting the summary sends the whole chat again.

import type { ChatMessage } from "./api.ts";

/** On a summary, in the message's `metadata.custom`: how many of the
 * messages above it are still sent as written. */
export const COMPACTED_KEY = "compacted";

/** Exchanges kept as written. */
const KEEP = 2;

type Turn = { role: string; text: string; failed: boolean; summaryKeeps?: number };

export function summaryKeeps(custom: Record<string, unknown> | undefined): number | undefined {
  const mark = custom?.[COMPACTED_KEY];
  return typeof mark === "number" && mark >= 0 ? Math.floor(mark) : undefined;
}

/** The index of the summary that counts, or -1. */
function lastSummary(turns: readonly Turn[]): number {
  let at = turns.length - 1;
  while (at >= 0 && (turns[at].summaryKeeps === undefined || turns[at].failed || !turns[at].text.trim())) at--;
  return at;
}

/** The turns still sent as written, and the summary of the ones before. */
export function liveTurns<T extends Turn>(turns: readonly T[]): { summary: string | null; live: T[] } {
  const written = (turn: T) => turn.summaryKeeps === undefined;
  const at = lastSummary(turns);
  if (at < 0) return { summary: null, live: turns.filter(written) };
  const kept = turns.slice(Math.max(0, at - turns[at].summaryKeeps!), at);
  return { summary: turns[at].text.trim(), live: [...kept, ...turns.slice(at + 1)].filter(written) };
}

/** Where to cut: the turns to summarise, an earlier summary among them, and
 * how many stay. `null` when there is nothing to summarise. */
export function cutForSummary<T extends Turn>(turns: readonly T[]): { older: T[]; keeps: number } | null {
  const { live } = liveTurns(turns);
  const asked = live.filter((turn) => turn.role === "user" && !turn.failed);
  if (!live.some((turn) => turn.role === "assistant" && !turn.failed)) return null;
  const first = asked.length > KEEP ? asked[asked.length - KEEP] : null;
  const older = first ? live.slice(0, live.indexOf(first)) : live;
  // The last summary stands for what it replaced, and goes in front.
  const last = turns[lastSummary(turns)];
  return {
    older: last ? [last, ...older] : older,
    keeps: first ? turns.length - turns.indexOf(first) : 0,
  };
}

export const withSummary = (summary: string, text: string) =>
  `[Summary of our conversation so far]\n${summary}\n[End of the summary]${text && `\n\n${text}`}`;

/** Shortens messages to `share` of their length, so that a chat with no
 * room left can still be summarised. The long ones give, and keep how they
 * begin and how they end. */
export function shorten(messages: readonly ChatMessage[], share: number): ChatMessage[] {
  if (share >= 1) return [...messages];
  const texts = messages.map((m) => (typeof m.content === "string" ? m.content : ""));
  const total = texts.reduce((n, t) => n + t.length, 0);
  // The one length that, as a limit on every text, leaves the right total.
  let limit = 0;
  let room = Math.max(0, total * share);
  const lengths = texts.map((t) => t.length).sort((a, b) => a - b);
  for (const [i, length] of lengths.entries()) {
    limit = room / (lengths.length - i);
    if (length > limit) break;
    room -= length;
  }
  return messages.map((m, i) => {
    const text = texts[i];
    if (text.length <= limit) return m;
    const half = Math.max(0, Math.floor((limit - LEFT_OUT.length) / 2));
    return { ...m, content: text.slice(0, half) + LEFT_OUT + (half ? text.slice(-half) : "") };
  });
}

const LEFT_OUT = "\n[… part left out …]\n";

/** How much of a summary's messages fits, when the whole chat, `all`, takes
 * `used` of `size` tokens: they get seven tenths, the summary the rest. */
export function summaryShare(
  cut: readonly ChatMessage[],
  all: readonly ChatMessage[],
  used: number | null,
  size: number | null,
): number {
  if (!used || !size) return 1;
  const chars = (messages: readonly ChatMessage[]) =>
    messages.reduce((n, m) => n + (typeof m.content === "string" ? m.content.length : 0), 0);
  const tokens = (used * chars(cut)) / Math.max(1, chars(all));
  return (0.7 * size) / Math.max(1, tokens);
}

export const SUMMARY_REQUEST = `Write a summary of our conversation that will replace it, so that we can go on from the summary alone. Keep what a next answer could need: what I want and any limits I set, facts, names, numbers and code that still matter, what was decided and why, and what is still open. If the conversation starts with an earlier summary, keep what still holds from it. Leave out pleasantries. Answer with the summary only, in the language of the conversation.`;
