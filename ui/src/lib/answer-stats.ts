// How an answer ended, and what the server measured about it.

import type { Usage } from "./api.ts";

/**
 * What the UI prints under an answer.
 *
 * `line` is the server's `usage`, formatted. `outcome` says how the
 * generation ended when that is not simply "it finished" -- a short
 * answer and a truncated one look identical otherwise, and `length` is
 * the one that used to render as silence: the model was cut off, most
 * often inside its own thinking, and nothing said so.
 */
export type AnswerStats = {
  line: string;
  requestId: string | null;
  outcome: "ok" | "length" | "stopped-by-you" | "stopped-by-server" | "error";
  usage: Usage | null;
};

/** One object, not one per call: a store selector may return it. */
const STOPPED: AnswerStats = {
  line: "",
  requestId: null,
  outcome: "stopped-by-you",
  usage: null,
};

/**
 * An answer's stats, or what its status says when there are none.
 *
 * assistant-ui drops everything an adapter yields once Stop is pressed,
 * so a stopped answer never receives stats of its own. Its status is the
 * only record, and the status is not stored: without this the answer had
 * no "stopped" and no Continue, and came back from a reload as finished.
 */
export function statsOf(message: {
  status?: { type: string; reason?: string };
  metadata?: Record<string, unknown>;
}): AnswerStats | undefined {
  const custom = message.metadata?.custom as { stats?: AnswerStats } | undefined;
  if (custom?.stats) return custom.stats;
  const { type, reason } = message.status ?? {};
  return type === "incomplete" && reason === "cancelled" ? STOPPED : undefined;
}
