// Which models this browser keeps at hand: starred, hidden from the menu,
// and lately used.

import type { ModelEntry } from "./api.ts";

export type Marks = { starred: string[]; hidden: string[]; recent: string[] };

const KEY = "frink.studio.models.v1";
const RECENT = 3;
/** In a shorter list the last ones used are in sight already. */
const LONG_LIST = 6;

export const NO_MARKS: Marks = { starred: [], hidden: [], recent: [] };

export function parseMarks(value: unknown): Marks {
  const given = (value && typeof value === "object" ? value : {}) as Record<string, unknown>;
  const ids = (key: keyof Marks) => {
    const list = given[key];
    return Array.isArray(list) ? list.filter((id): id is string => typeof id === "string") : [];
  };
  return { starred: ids("starred"), hidden: ids("hidden"), recent: ids("recent") };
}

/** A star shows a model again, and hiding one takes its star. */
export function toggled(marks: Marks, which: "starred" | "hidden", id: string): Marks {
  const without = (list: string[]) => list.filter((other) => other !== id);
  if (marks[which].includes(id)) return { ...marks, [which]: without(marks[which]) };
  const other = which === "starred" ? "hidden" : "starred";
  return { ...marks, [which]: [...marks[which], id], [other]: without(marks[other]) };
}

export function used(marks: Marks, id: string): Marks {
  if (marks.recent[0] === id) return marks;
  return { ...marks, recent: [id, ...marks.recent.filter((other) => other !== id)].slice(0, RECENT) };
}

export type ModelSection = { label: string | null; models: ModelEntry[] };

/** The menu's list. The loaded model is never hidden, and a search looks
 * through the hidden ones too. */
export function menuSections(
  models: readonly ModelEntry[],
  marks: Marks,
  active: string | null | undefined,
  query: string,
): ModelSection[] {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  if (words.length) {
    const found = models.filter((m) => {
      const text = [m.id, m.quant, m.arch].join(" ").toLowerCase();
      return words.every((word) => text.includes(word));
    });
    return found.length ? [{ label: null, models: found }] : [];
  }
  const shown = models.filter((m) => m.id === active || !marks.hidden.includes(m.id));
  const starred = shown.filter((m) => marks.starred.includes(m.id));
  const recent =
    shown.length > LONG_LIST
      ? marks.recent.flatMap((id) => shown.find((m) => m.id === id && !starred.includes(m)) ?? [])
      : [];
  const rest = shown.filter((m) => !starred.includes(m) && !recent.includes(m));
  const named = starred.length + recent.length > 0;
  return [
    { label: "Starred", models: starred },
    { label: "Recent", models: recent },
    { label: named ? "All" : null, models: rest },
  ].filter((section) => section.models.length);
}

let current: Marks | null = null;
const listeners = new Set<() => void>();

export function marks(): Marks {
  if (current) return current;
  try {
    current = parseMarks(JSON.parse(localStorage.getItem(KEY) ?? "null"));
  } catch {
    current = NO_MARKS;
  }
  return current;
}

export function setMarks(next: Marks) {
  if (next === marks()) return;
  current = next;
  try {
    localStorage.setItem(KEY, JSON.stringify(next));
  } catch {
    /* private browsing: they last until the page closes */
  }
  for (const listener of listeners) listener();
}

export function onMarksChange(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}
