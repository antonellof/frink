// A question of an agent's, as its card shows it: all of what the server
// sent, whatever this page understands of it.
import { diffRows, fileLines, type Row } from "./line-diff.ts";

/** `frink_api::agents::AgentAsk`. The fields of its `kind` beside these. */
export type AgentAsk = {
  id: string;
  call: string;
  tool: string;
  kind: string;
  input: string;
  notes: string[];
} & Record<string, unknown>;

export type Part =
  | { type: "text"; label: string; text: string }
  | { type: "diff"; label: string; rows: Row[]; numbered: boolean };

export type AskView = {
  question: string;
  /** What the button that allows it says. `null`: it cannot be allowed,
   * because it cannot be shown. */
  yes: string | null;
  parts: Part[];
  notes: string[];
};

const COMMON = ["id", "call", "tool", "kind", "input", "notes"];
const FIELDS: Record<string, string[]> = {
  command: ["command"],
  read: ["path"],
  write: ["path", "content", "before", "new_file"],
  edit: ["path", "edits"],
};

const isText = (value: unknown): value is string => typeof value === "string";
const path = (text: string): Part => ({ type: "text", label: "File", text });

type Edit = { old: string; new: string };
const isEdit = (edit: unknown): edit is Edit => {
  const { old, new: put, ...more } = (edit ?? {}) as Record<string, unknown>;
  return isText(old) && isText(put) && !Object.keys(more).length;
};

/** The parts of a kind this page knows, when all of them are there. */
function known(ask: AgentAsk): Omit<AskView, "notes"> | null {
  const { kind, command, content, before, edits } = ask;
  if (kind === "command")
    return isText(command)
      ? { question: "Run this command?", yes: "Yes, run it", parts: [{ type: "text", label: "Command", text: command }] }
      : null;
  if (!isText(ask.path)) return null;
  if (kind === "read") return { question: "Read this file?", yes: "Yes, read it", parts: [path(ask.path)] };
  if (kind === "write" && isText(content) && (before === null || isText(before))) {
    const rows = diffRows(before === null ? [] : fileLines(before), fileLines(content));
    // Only the server knows whether something is there that it does not show.
    const label =
      before !== null
        ? "What changes in it"
        : ask.new_file === true
          ? "A new file, with all it will hold"
          : "All it will hold. What it may replace is not shown";
    const parts: Part[] = [path(ask.path), { type: "diff", label, rows, numbered: true }];
    return { question: "Write this file?", yes: "Yes, write it", parts };
  }
  if (kind === "edit" && Array.isArray(edits) && edits.length && edits.every(isEdit)) {
    const parts = edits.map((edit, i): Part => ({
      type: "diff",
      label: edits.length > 1 ? `Change ${i + 1} of ${edits.length}` : "What changes in it",
      rows: diffRows(edit.old.split("\n"), edit.new.split("\n")),
      numbered: false,
    }));
    return { question: "Change this file?", yes: "Yes, change it", parts: [path(ask.path), ...parts] };
  }
  return null;
}

export function askView(ask: AgentAsk): AskView {
  const seen = known(ask);
  const notes = Array.isArray(ask.notes) ? ask.notes.map(String) : [];
  // A newer server may say more than this page has a place for.
  const shown = [...COMMON, ...(seen ? (FIELDS[ask.kind] ?? []) : [])];
  for (const [name, value] of Object.entries(ask))
    if (!shown.includes(name)) notes.push(`The server also says ${name} = ${JSON.stringify(value)}.`);
  if (seen) return { ...seen, notes };
  const whole = isText(ask.input);
  if (!whole) notes.push("The server sent no text of it, so it cannot be allowed here.");
  return {
    question: `Use the tool ${ask.tool}?`,
    yes: whole ? "Yes, allow it" : null,
    parts: whole ? [{ type: "text", label: "What it is given", text: ask.input }] : [],
    notes,
  };
}

/** What a call that needed no answer does, in one line. */
export function callLine(input: string): string {
  let given: unknown;
  try {
    given = JSON.parse(input);
  } catch {
    return input;
  }
  const { path, command } = (given ?? {}) as Record<string, unknown>;
  const only = [path, command].filter(isText);
  return only.length === 1 && Object.keys(given as object).length === 1 ? only[0] : input;
}

export const BY: Record<string, string> = {
  user: "you said no",
  timeout: "no: nobody answered in time",
  no_page: "no: no page was open on the session",
  stopped: "no: the turn was stopped",
  ended: "no: the agent ended first",
};
