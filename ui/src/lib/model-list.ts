// The order of the Models page.

import type { ModelEntry } from "./api.ts";
import { fileKindOf } from "./model-files.ts";

export type LibrarySort = "name" | "large" | "small";

/** What matches every word: the loaded model first, then the starred, then
 * the rest, and last the files that are not models of their own. */
export function sortedModels(
  models: readonly ModelEntry[],
  query: string,
  sort: LibrarySort,
  active: string | null,
  starred: readonly string[],
): ModelEntry[] {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  const rank = (m: ModelEntry) =>
    m.id === active ? 0 : fileKindOf(m) !== "model" ? 3 : starred.includes(m.id) ? 1 : 2;
  const byName = (a: ModelEntry, b: ModelEntry) =>
    a.id.localeCompare(b.id, undefined, { numeric: true, sensitivity: "base" });
  const size = (m: ModelEntry) => m.size_bytes ?? 0;
  const order = {
    name: byName,
    large: (a: ModelEntry, b: ModelEntry) => size(b) - size(a),
    small: (a: ModelEntry, b: ModelEntry) => size(a) - size(b),
  }[sort];
  return models
    .filter((m) => {
      const text = [m.id, m.quant, m.arch].join(" ").toLowerCase();
      return words.every((word) => text.includes(word));
    })
    .sort((a, b) => rank(a) - rank(b) || order(a, b) || byName(a, b));
}
