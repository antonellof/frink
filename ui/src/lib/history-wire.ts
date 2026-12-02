// The transcript as the server receives it: which turns are replayed,
// and with what.
//
// Pure so it can be pinned without a thread runtime. `runtime.ts`
// flattens assistant-ui's messages into `HistoryTurn`s and sends what
// this returns.

import type { ChatMessage } from "./api.ts";

export type HistoryTurn = {
  role: string;
  /** The turn's answer text, its thought left out. */
  text: string;
  /** The run ended in an error rather than an answer. */
  failed: boolean;
};

/**
 * The user and assistant turns, answers only.
 *
 * A failed turn carries no answer worth replaying and is dropped. An
 * assistant turn cut off inside its thought has no answer either, but
 * it is still a turn: it goes back with empty content, so the history
 * keeps alternating. Dropping it left two user turns in a row, which a
 * template that enforces alternation refuses. Its thought is not sent;
 * `Continue` on that turn is the path that sends it back.
 */
export function historyToWire(turns: readonly HistoryTurn[]): ChatMessage[] {
  const wire: ChatMessage[] = [];
  for (const turn of turns) {
    if (turn.role !== "user" && turn.role !== "assistant") continue;
    if (turn.failed) continue;
    if (!turn.text && turn.role !== "assistant") continue;
    wire.push({ role: turn.role, content: turn.text });
  }
  return wire;
}
