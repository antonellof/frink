// What each setting is called, once: the settings window draws its rows from
// this, and the search finds them in it.

import { SAMPLERS } from "./samplers.ts";

export const SETTING_SECTIONS = {
  general: "General",
  display: "Display",
  sampling: "Sampling & Penalties",
  files: "Import/Export",
  developer: "Developer",
} as const;

export type SectionId = keyof typeof SETTING_SECTIONS;
export type SettingFact = { id: string; section: SectionId; label: string; hint: string };

const FACTS = {
  theme: ["general", "Theme", "System follows what your computer is set to."],
  system: ["general", "System prompt", "The first message of every request. It stays when the model changes."],
  sendOnEnter: ["general", "Enter sends", "Off, Enter starts a new line and Ctrl or ⌘ with Enter sends."],
  followAnswer: ["display", "Scroll with the answer", "Off, your question stays at the top and the answer grows under it."],
  modelTitles: ["general", "Titles written by the model", "One more short request after the first answer. Off, a chat is named by its first line."],
  titlePrompt: ["general", "What asks for a title", "{{USER}} and {{ASSISTANT}} stand for the first question and its answer. Empty, Studio's own words are used."],
  autoCompact: ["general", "Summarise a full chat", "When an answer leaves the context four fifths full, the older messages are summarised before you go on."],
  summaryPrompt: ["general", "What asks for a summary", "Sent after the messages to summarise. Empty, Studio's own words are used."],
  pasteAsFileChars: ["general", "Add a long paste as a file", "Past this many characters. 0 always pastes the text."],
  showStats: ["display", "Timings under an answer", "The server's own numbers: tokens, time to the first one, speed."],
  makerIcons: ["display", "Icons of model makers", "Hugging Face serves them, and is told which makers' models you have, not which models. Off, a model has its first letters."],
  customCss: ["display", "Your own CSS", "Added to this page, in this browser."],
  maxTokens: ["general", "max_tokens", "The longest answer, its thinking included. Empty, the context is the limit."],
  reasoningBudget: ["general", "reasoning_budget_tokens", "Thinking allowed before the answer has to begin. 0 skips it."],
  pdfAsImages: ["general", "PDF pages as images", "For models that read images: tables and drawings are seen, and each page fills more of the context. A scanned PDF is always sent this way."],
  pdfDpi: ["general", "Sharpness of PDF pages", "Pixels to the inch, 72 to 216, when pages go as images. More shows small print, and makes the saved chat larger: it holds 8 MB in all."],
  sendThoughts: ["general", "Send earlier thoughts back", "The model then sees how it reached its answers, and the context fills faster."],
  temperature: ["sampling", "temperature", "Higher is more varied. 0 always takes the likeliest token."],
  topK: ["sampling", "top_k", "Keeps the k likeliest tokens. 0 keeps all."],
  topP: ["sampling", "top_p", "Keeps the likeliest tokens that add up to this."],
  minP: ["sampling", "min_p", "Drops tokens less likely than this share of the best one."],
  samplers: ["sampling", "samplers", "The order they run in, separated by semicolons. One left out does not run."],
  customJson: ["developer", "Custom fields", "A JSON object added to every request, over the settings above. The server ignores a field it does not know."],
  mcpSeconds: ["developer", "Time limit of a tool server", "Seconds that one call may take. 0 waits as long as it takes."],
  toolsJson: ["developer", "Your own tools", "A JSON list of tools, each with a name, a description and parameters. Turn them on in the chat's Tools menu. When the model calls one, you type its result."],
} as const satisfies Record<string, readonly [SectionId, string, string]>;

export type FactId = keyof typeof FACTS;

export function settingFact(id: FactId): SettingFact {
  const [section, label, hint] = FACTS[id];
  return { id, section, label, hint };
}

export const samplerFact = ({ key, what }: { key: string; what: string }): SettingFact => ({
  id: key,
  section: "sampling",
  label: key,
  hint: what,
});

export const SETTING_FACTS: readonly SettingFact[] = [
  ...(Object.keys(FACTS) as FactId[]).map(settingFact),
  ...SAMPLERS.map(samplerFact),
];

/** The words of a query, each of which has to be found. */
export const wordsOf = (query: string) => query.toLowerCase().split(/\s+/).filter(Boolean);

export function matchesSetting({ id, section, label, hint }: SettingFact, words: readonly string[]): boolean {
  const about = `${SETTING_SECTIONS[section]} ${label} ${hint} ${id}`.toLowerCase();
  return words.every((word) => about.includes(word));
}
