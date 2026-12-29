// Which tools a chat offers the model, and which of them may run unasked.
// Kept apart from the settings a file can carry: importing one must not
// allow anything.

export type ToolChoice = {
  /** Offered to the model. */
  on: string[];
  /** Run without a question. */
  always: string[];
};

const KEY = "frink.studio.tools.v1";
const NONE: ToolChoice = { on: [], always: [] };

export function parseChoice(value: unknown): ToolChoice {
  const given = (value && typeof value === "object" ? value : {}) as Record<string, unknown>;
  const names = (key: keyof ToolChoice) => {
    const list = given[key];
    return Array.isArray(list)
      ? [...new Set(list.filter((n): n is string => typeof n === "string"))]
      : [];
  };
  return { on: names("on"), always: names("always") };
}

export function withTool(choice: ToolChoice, key: keyof ToolChoice, name: string, set: boolean): ToolChoice {
  const rest = choice[key].filter((n) => n !== name);
  return { ...choice, [key]: set ? [...rest, name] : rest };
}

let current: ToolChoice | null = null;
const listeners = new Set<() => void>();

export function toolChoice(): ToolChoice {
  if (current) return current;
  try {
    current = parseChoice(JSON.parse(localStorage.getItem(KEY) ?? "null"));
  } catch {
    current = NONE;
  }
  return current;
}

export function setTool(key: keyof ToolChoice, name: string, set: boolean) {
  current = withTool(toolChoice(), key, name, set);
  try {
    localStorage.setItem(KEY, JSON.stringify(current));
  } catch {
    /* private browsing: it lasts until the page closes */
  }
  for (const listener of listeners) listener();
}

export function onToolChoice(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}
