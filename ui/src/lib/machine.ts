// What the server's machine is, and what would fit in it.

import type { HubRepo, Quant, RepoFiles } from "./hub.ts";
import { fmtBytes, isNum } from "./format.ts";

/** The answer of `GET /admin/host`. */
export type Host = {
  processor?: string | null;
  gpu?: string | null;
  memory_bytes?: number | null;
  gpu_memory_bytes?: number | null;
  free_disk_bytes?: number | null;
  architectures?: string[];
};

/** `Apple M4 · 64 GB memory · 300 GB free disk`, of what is known. */
export function machineLine(host: Host | null): string {
  const size = (bytes: number) => fmtBytes(bytes).replace(/\.0+ /, " ");
  // On Apple silicon both are one chip.
  const gpu = host?.gpu && host.gpu !== host.processor ? host.gpu : null;
  return [
    host?.processor,
    gpu,
    isNum(host?.memory_bytes) ? `${size(host.memory_bytes)} memory` : null,
    isNum(host?.free_disk_bytes) ? `${size(host.free_disk_bytes)} free disk` : null,
  ]
    .filter(Boolean)
    .join(" · ");
}

/** Beside its weights a model needs room for the chat and for the work of
 * a step. */
const ROOM = 1.15;
/** Without a card that states its limit, what the system can spare. */
const SHARE = 0.75;

/** The most memory a model may take. `null` where the server cannot say. */
export function modelRoom(host: Host | null): number | null {
  if (isNum(host?.gpu_memory_bytes)) return host.gpu_memory_bytes;
  return isNum(host?.memory_bytes) ? host.memory_bytes * SHARE : null;
}

export type Fit = { share: number; fits: boolean; label: string };

/** How a file of `bytes` sits in the machine. */
export function fitOf(bytes: number | null | undefined, host: Host | null): Fit | null {
  const room = modelRoom(host);
  if (!isNum(bytes) || !room) return null;
  const share = (bytes * ROOM) / room;
  return {
    share,
    fits: share <= 1,
    label: share <= 0.85 ? "Fits in memory" : share <= 1 ? "Just fits" : "Larger than memory",
  };
}

/** Finer than this is seldom worth its memory. */
const ENOUGH = /^(UD-|I1-)?Q8/;

/** The finest build that fits, up to 8 bits; else the smallest there is. */
export function bestQuant(quants: readonly Quant[], host: Host | null): Quant | null {
  const fitting = quants.filter((q) => fitOf(q.bytes, host)?.fits ?? /Q4_K_M/.test(q.name));
  const sane = fitting.filter((q) => ENOUGH.test(q.name) || !/^(BF16|F16|F32|FP16)$/.test(q.name));
  return sane.at(-1) ?? fitting.at(-1) ?? quants[0] ?? null;
}

/** Whether this server runs the family; `null` when either side is unknown. */
export function runsHere(arch: string | null | undefined, host: Host | null): boolean | null {
  if (!arch || !host?.architectures?.length) return null;
  return host.architectures.includes(arch);
}

export type Pick = { repo: HubRepo; quant: Quant };

/** Rebuilt by others to answer what the original refuses: never put
 * forward, only found by a search. */
const ALTERED = /uncensored|abliterat|heretic|jailbr|nsfw/i;

/** The largest of `repos` that run here and fit, one per model whoever
 * packed it. A larger model is, as a rule, the better one. */
export function picksFor(
  repos: readonly HubRepo[],
  files: ReadonlyMap<string, RepoFiles>,
  host: Host | null,
  count = 3,
): Pick[] {
  const seen = new Set<string>();
  return repos
    .flatMap((repo): Pick[] => {
      if (repo.gated || ALTERED.test(repo.id) || !runsHere(repo.arch, host)) return [];
      const quant = bestQuant(files.get(repo.id)?.quants ?? [], host);
      return quant && fitOf(quant.bytes, host)?.fits ? [{ repo, quant }] : [];
    })
    .sort((a, b) => (b.repo.params ?? 0) - (a.repo.params ?? 0))
    .filter(({ repo }) => {
      const key = repo.name.toLowerCase().replace(/[-_ ]mtp$/, "").replace(/[^a-z0-9]/g, "");
      return !seen.has(key) && !!seen.add(key);
    })
    .slice(0, count);
}
