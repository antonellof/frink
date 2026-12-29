// What was typed and not sent, kept per chat in this browser.

const KEY = "frink.studio.drafts.v1";
/** The chat that has no id yet. */
export const NEW_CHAT = "new";
/** Old drafts go first past this many. */
export const MAX_DRAFTS = 50;

export type Drafts = Record<string, string>;

/** `drafts` with `text` for `chat`, last. An empty draft is none. */
export function withDraft(drafts: Drafts, chat: string, text: string): Drafts {
  const { [chat]: _old, ...rest } = drafts;
  if (!text.trim()) return rest;
  return Object.fromEntries([...Object.entries(rest), [chat, text]].slice(-MAX_DRAFTS));
}

export function loadDrafts(): Drafts {
  try {
    const parsed: unknown = JSON.parse(localStorage.getItem(KEY) ?? "{}");
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return {};
    return Object.fromEntries(
      Object.entries(parsed).filter((entry) => typeof entry[1] === "string"),
    );
  } catch {
    return {};
  }
}

export function saveDraft(chat: string, text: string) {
  try {
    localStorage.setItem(KEY, JSON.stringify(withDraft(loadDrafts(), chat, text)));
  } catch {
    /* quota or private browsing: the box still holds it */
  }
}
