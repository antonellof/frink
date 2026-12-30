// What the server says about an answer while it is being made.

import { fmtInt, fmtNum, isNum } from "./format.ts";

export const LIVE_KEY = "live";

/** `prompt_progress` of a stream sent with `return_progress`. */
export type PromptProgress = { total: number; cache: number; processed: number; time_ms: number };

export type Live = { prompt?: PromptProgress; rate?: number };

/** A shorter prompt is usually read before anyone could look. */
const WORTH_SAYING = 1000;
/** And where it is not, as with a model read from disk, it is said after this
 * many seconds. */
const LONG_WAIT = 3;

export function readLive(custom: unknown): Live | null {
  const live = (custom as Record<string, unknown> | undefined)?.[LIVE_KEY];
  return live && typeof live === "object" ? live : null;
}

/** What is said before the first token, with how much is done where the
 * server has counted some of it. */
export function readingLine(live: Live | null, seconds = 0): { text: string; done: number | null } | null {
  const p = live?.prompt;
  const long = seconds >= LONG_WAIT;
  if (!p || !isNum(p.total)) return long ? { text: "Waiting for the model", done: null } : null;
  if (p.total - p.cache < WORTH_SAYING && !long) return null;
  // The first report is made before any work: it is not a measurement.
  const some = p.processed > p.cache && p.processed < p.total;
  return some
    ? {
        text: `Reading ${fmtInt(p.processed)} of ${fmtInt(p.total)} tokens`,
        done: p.processed / p.total,
      }
    : { text: `Reading ${fmtInt(p.total)} tokens`, done: null };
}

/** The speed so far, once there are enough tokens to call it one. */
export function rateOf(timings: { predicted_n?: number; predicted_per_second?: number }): number | null {
  const { predicted_n: n, predicted_per_second: rate } = timings;
  return isNum(n) && n >= 8 && isNum(rate) && rate > 0 ? rate : null;
}

export const rateLine = (live: Live | null): string | null =>
  isNum(live?.rate) ? `${fmtNum(live.rate, live.rate < 10 ? 1 : 0)} tok/s` : null;
