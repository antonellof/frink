// What the answers of a chat say about it: how full the context is, and
// the system prompt the chat has of its own.

import { answerPhase, promptPhase, type AnswerStats } from "./answer-stats.ts";
import type { Usage } from "./api.ts";
import { summaryKeeps } from "./compact.ts";

/** Which model wrote an answer, in the message's `metadata.custom`. */
export const MODEL_KEY = "model";
/** The chat's own system prompt when an answer was asked for. */
export const SYSTEM_KEY = "system";

type Message = { role: string; metadata?: { custom?: Record<string, unknown> } };

function lastOf<T>(messages: readonly Message[], read: (message: Message) => T | null): T | null {
  for (let i = messages.length - 1; i >= 0; i--) {
    const found = messages[i].role === "assistant" ? read(messages[i]) : null;
    if (found !== null) return found;
  }
  return null;
}

/** The tokens the last measured answer left in the context: its prompt,
 * which is the whole chat, and itself. */
export function contextTokens(messages: readonly Message[]): number | null {
  const tokens = lastOf(messages, ({ metadata }) => {
    const custom = metadata?.custom;
    // What a summary was written from is no longer in the context, and what
    // it left there is known with the next answer.
    if (typeof summaryKeeps(custom) === "number" && custom?.stats) return NaN;
    const usage = (custom?.stats as AnswerStats | undefined)?.usage;
    if (typeof usage?.prompt_tokens !== "number") return null;
    return usage.prompt_tokens + (usage.completion_tokens ?? 0);
  });
  return Number.isNaN(tokens) ? null : tokens;
}

/** What the server counted over a chat's answers. */
export type ChatUse = {
  /** Over every answer: tokens read, tokens it still held, tokens written. */
  read: number;
  cached: number;
  written: number;
  /** Tokens a second over the answers that were timed. */
  readRate: number | null;
  writeRate: number | null;
  /** The last answer's own. */
  last: { prompt: number; cached: number; written: number };
};

/** `null` before the server has counted an answer. */
export function chatUse(messages: readonly Message[]): ChatUse | null {
  const use = { read: 0, cached: 0, written: 0 };
  const timed = { read: 0, readMs: 0, written: 0, writtenMs: 0 };
  let last: Usage | null = null;
  for (const { role, metadata } of messages) {
    const usage = (metadata?.custom?.stats as AnswerStats | undefined)?.usage;
    if (role !== "assistant" || typeof usage?.prompt_tokens !== "number") continue;
    last = usage;
    const prompt = promptPhase(usage);
    const answer = answerPhase(usage);
    use.read += prompt?.tokens ?? 0;
    use.cached += usage.cached_tokens ?? 0;
    use.written += answer?.tokens ?? 0;
    if (prompt?.ms) {
      timed.read += prompt.tokens;
      timed.readMs += prompt.ms;
    }
    if (answer?.ms) {
      timed.written += answer.tokens;
      timed.writtenMs += answer.ms;
    }
  }
  if (!last) return null;
  const rate = (tokens: number, ms: number) => (tokens && ms ? (tokens / ms) * 1000 : null);
  return {
    ...use,
    readRate: rate(timed.read, timed.readMs),
    writeRate: rate(timed.written, timed.writtenMs),
    last: {
      prompt: last.prompt_tokens ?? 0,
      cached: last.cached_tokens ?? 0,
      written: last.completion_tokens ?? 0,
    },
  };
}

/** Little enough is left that a chat should be summarised: the next question
 * and its answer have to fit as well. */
export const nearlyFull = (used: number | null, size: number | null): boolean =>
  used !== null && !!size && used / size >= 0.8;

/**
 * The chat's own system prompt, as its last answer recorded it.
 *
 * It is written with each answer, not once: the store only appends, and a
 * branch then keeps the prompt it was written under. `""` is a chat that
 * went back to the prompt in Settings.
 */
export function recordedSystem(messages: readonly Message[]): string | null {
  return lastOf(messages, ({ metadata }) => {
    const system = metadata?.custom?.[SYSTEM_KEY];
    return typeof system === "string" ? system : null;
  });
}
