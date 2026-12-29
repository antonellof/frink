// A summary in place of a chat's older turns.
//
// The store only appends, so nothing is removed: the summary is one more
// answer, marked, and what is above it stops being sent, but for the last
// exchanges. Deleting the summary sends the whole chat again.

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

export const SUMMARY_REQUEST = `Write a summary of our conversation that will replace it, so that we can go on from the summary alone. Keep what a next answer could need: what I want and any limits I set, facts, names, numbers and code that still matter, what was decided and why, and what is still open. If the conversation starts with an earlier summary, keep what still holds from it. Leave out pleasantries. Answer with the summary only, in the language of the conversation.`;
