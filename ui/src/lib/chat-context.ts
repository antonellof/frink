// What the answers of a chat say about it: how full the context is, and
// the system prompt the chat has of its own.

import type { AnswerStats } from "./answer-stats.ts";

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
  return lastOf(messages, ({ metadata }) => {
    const usage = (metadata?.custom?.stats as AnswerStats | undefined)?.usage;
    if (typeof usage?.prompt_tokens !== "number") return null;
    return usage.prompt_tokens + (usage.completion_tokens ?? 0);
  });
}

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
