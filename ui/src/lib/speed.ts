// How fast a model would write here, judged by the answers this machine
// has given.
//
// Writing a token reads the weights once, so the bytes read per second on
// one model tell roughly how long another takes. Nothing is claimed before
// there is an answer to judge by.

import { isNum } from "./format.ts";

const KEY = "frink.studio.speed.v1";
const KEPT = 12;
/** A shorter answer is mostly its first steps. */
const LONG_ENOUGH = 32;

/** One model's best answer so far. */
export type Sample = { model: string; bytes: number; rate: number };

/** The share of the weights a token reads: `35B-A3B` uses 3 of 35. */
export function activeShare(name: string): number {
  const m = /(\d+(?:\.\d+)?)B[-_ .]A(\d+(?:\.\d+)?)B/i.exec(name);
  const share = m ? Number(m[2]) / Number(m[1]) : 1;
  return share > 0 && share < 1 ? share : 1;
}

export function parseSamples(value: unknown): Sample[] {
  if (!Array.isArray(value)) return [];
  return value.filter(
    (s): s is Sample => typeof s?.model === "string" && s.bytes > 0 && s.rate > 0,
  );
}

export function withSample(samples: readonly Sample[], next: Sample): Sample[] {
  const old = samples.find((s) => s.model === next.model);
  const best = old && old.rate > next.rate ? old : next;
  return [best, ...samples.filter((s) => s.model !== next.model)].slice(0, KEPT);
}

/** Tokens a second for `bytes` of weights, or `null`. The model nearest in
 * size is the best judge. */
export function estimate(
  samples: readonly Sample[],
  name: string,
  bytes: number | null | undefined,
): { rate: number; from: string; measured: boolean } | null {
  if (!isNum(bytes) || bytes <= 0) return null;
  const own = samples.find((s) => s.model === name);
  if (own) return { rate: own.rate, from: own.model, measured: true };
  const reads = (n: string, b: number) => b * activeShare(n);
  const wanted = reads(name, bytes);
  const gap = (s: Sample) => Math.abs(Math.log(reads(s.model, s.bytes) / wanted));
  const near = [...samples].sort((a, b) => gap(a) - gap(b))[0];
  if (!near) return null;
  return {
    rate: (near.rate * reads(near.model, near.bytes)) / wanted,
    from: near.model,
    measured: false,
  };
}

export function samples(): Sample[] {
  try {
    return parseSamples(JSON.parse(localStorage.getItem(KEY) ?? "null"));
  } catch {
    return [];
  }
}

/** Keeps what a finished answer says. */
export function noteSpeed(
  model: string | null,
  bytes: number | null | undefined,
  tokens: number | null | undefined,
  rate: number | null | undefined,
) {
  if (!model || !isNum(bytes) || !isNum(tokens) || !isNum(rate)) return;
  if (tokens < LONG_ENOUGH || rate <= 0 || bytes <= 0) return;
  try {
    localStorage.setItem(KEY, JSON.stringify(withSample(samples(), { model, bytes, rate })));
  } catch {
    /* private browsing: no estimates */
  }
}
