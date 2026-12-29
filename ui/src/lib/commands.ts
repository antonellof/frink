// What a `/` at the start of a message offers.

export const COMMANDS = [
  { name: "compact", what: "Summarise the chat, to free its context" },
  { name: "image", what: "Create an image" },
  { name: "model", what: "Switch the model" },
  { name: "new", what: "Start a new chat" },
  { name: "settings", what: "Open the settings" },
  { name: "system", what: "Give this chat its own system prompt" },
] as const;

export type Command = (typeof COMMANDS)[number];

/** Those of `names` that `text` is the start of. Anything after the name is a
 * message, and so is a slash with no command behind it. */
export function commandsFor<T extends { name: string }>(text: string, names: readonly T[]): readonly T[] {
  const typed = /^\/(\S*)$/.exec(text)?.[1].toLowerCase();
  if (typed === undefined) return [];
  return names.filter(({ name }) => name.toLowerCase().startsWith(typed));
}
