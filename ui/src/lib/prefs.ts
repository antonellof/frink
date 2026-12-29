// How Studio behaves in this browser: what is not about a model.

export type Prefs = {
  /** Enter sends and Shift+Enter breaks the line; or Ctrl/⌘+Enter sends. */
  sendOnEnter: boolean;
  /** Scroll with the answer, instead of holding the question at the top. */
  followAnswer: boolean;
  /** The line of timings under an answer. */
  showStats: boolean;
  /** Send earlier thoughts back with the chat. */
  sendThoughts: boolean;
  /** A pasted text longer than this becomes a file. 0 never does it. */
  pasteAsFileChars: number;
  /** Send a PDF as pictures of its pages, to a model that reads images. */
  pdfAsImages: boolean;
  /** Pixels to the inch of those pictures. */
  pdfDpi: number;
  /** Have the model name a new chat, instead of using its first line. */
  modelTitles: boolean;
  /** What asks for a title and for a summary; empty, Studio's own words. */
  titlePrompt: string;
  summaryPrompt: string;
  /** Seconds a tool server has for one call. 0 waits as long as it takes. */
  mcpSeconds: number;
  /** Summarise a chat by itself when its context is nearly full. */
  autoCompact: boolean;
  /** Fields added to every request, as a JSON object. */
  customJson: string;
  /** Tools of the reader's own, as a JSON list of definitions. */
  toolsJson: string;
  customCss: string;
  /** Makers' icons, which Hugging Face serves. */
  makerIcons: boolean;
};

export const DEFAULT_PREFS: Prefs = {
  sendOnEnter: true,
  followAnswer: false,
  showStats: true,
  sendThoughts: false,
  pasteAsFileChars: 3000,
  pdfAsImages: false,
  pdfDpi: 144,
  modelTitles: false,
  titlePrompt: "",
  summaryPrompt: "",
  mcpSeconds: 300,
  autoCompact: false,
  customJson: "",
  toolsJson: "",
  customCss: "",
  makerIcons: true,
};

/** The numbers here, and where each has to lie. */
export const RANGES = {
  pasteAsFileChars: { min: 0, max: Infinity },
  pdfDpi: { min: 72, max: 216 },
  mcpSeconds: { min: 0, max: 86_400 },
} as const;

const KEY = "frink.studio.prefs.v1";

/** `value`'s settings, each the default where it is not one. */
export function parsePrefs(value: unknown): Prefs {
  const given = (value && typeof value === "object" ? value : {}) as Record<string, unknown>;
  const out: Record<string, unknown> = { ...DEFAULT_PREFS };
  for (const [key, fallback] of Object.entries(DEFAULT_PREFS)) {
    if (typeof given[key] === typeof fallback) out[key] = given[key];
  }
  const prefs = out as Prefs;
  for (const key of Object.keys(RANGES) as (keyof typeof RANGES)[]) {
    const n = Math.round(prefs[key]);
    prefs[key] = n >= RANGES[key].min && n <= RANGES[key].max ? n : DEFAULT_PREFS[key];
  }
  return prefs;
}

/** What Studio writes itself: another value would break the page. */
const OURS = ["messages", "tools", "stream", "stream_resumable", "continue_final_message"];

/** The custom fields, or why they cannot be sent. */
export function customFields(
  json: string,
): { fields: Record<string, unknown>; error: null } | { fields: null; error: string } {
  if (!json.trim()) return { fields: {}, error: null };
  let value: unknown;
  try {
    value = JSON.parse(json);
  } catch (cause) {
    return { fields: null, error: cause instanceof Error ? cause.message : String(cause) };
  }
  if (!value || typeof value !== "object" || Array.isArray(value))
    return { fields: null, error: 'It has to be an object, such as {"seed": 1}.' };
  const ours = OURS.find((key) => key in value);
  if (ours) return { fields: null, error: `Studio sets "${ours}" itself.` };
  return { fields: value as Record<string, unknown>, error: null };
}

let current: Prefs | null = null;
const listeners = new Set<() => void>();

export function prefs(): Prefs {
  if (current) return current;
  try {
    current = parsePrefs(JSON.parse(localStorage.getItem(KEY) ?? "null"));
  } catch {
    current = DEFAULT_PREFS;
  }
  return current;
}

export function setPrefs(next: Partial<Prefs>) {
  current = parsePrefs({ ...prefs(), ...next });
  try {
    localStorage.setItem(KEY, JSON.stringify(current));
  } catch {
    /* private browsing: they last until the page closes */
  }
  for (const listener of listeners) listener();
}

export function onPrefsChange(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

/** Keeps the reader's own CSS on the page, and other tabs in step. */
export function watchPrefs() {
  const style = document.createElement("style");
  document.head.append(style);
  const apply = () => (style.textContent = prefs().customCss);
  apply();
  onPrefsChange(apply);
  window.addEventListener("storage", (event) => {
    if (event.key !== KEY && event.key !== null) return;
    current = null;
    for (const listener of listeners) listener();
  });
}
