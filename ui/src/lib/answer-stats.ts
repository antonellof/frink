// How an answer ended, and what the server measured about it.

import type { Usage } from "./api.ts";
import { isNum } from "./format.ts";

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

/** Tokens the model went through, and how long it took by the server's clock. */
export type Phase = { tokens: number; ms: number | null; rate: number | null };

/**
 * What reading the prompt took. Tokens the server still held from an earlier
 * turn were not read again, so they count neither here nor in the speed.
 */
export function promptPhase(usage: Usage | null | undefined): Phase | null {
  if (!isNum(usage?.prompt_tokens)) return null;
  const cached = isNum(usage.cached_tokens) ? usage.cached_tokens : 0;
  const tokens = usage.prompt_tokens - cached;
  if (tokens <= 0) return null;
  const ms = isNum(usage.prompt_eval_duration_ms) ? usage.prompt_eval_duration_ms : null;
  return { tokens, ms, rate: ms ? (tokens / ms) * 1000 : null };
}

/** What writing the answer took. */
export function answerPhase(usage: Usage | null | undefined): Phase | null {
  if (!isNum(usage?.completion_tokens)) return null;
  const { completion_tokens: tokens, generation_duration_ms: ms, predicted_per_second: rate } = usage;
  return { tokens, ms: isNum(ms) ? ms : null, rate: isNum(rate) ? rate : null };
}
