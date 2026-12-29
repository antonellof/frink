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

/** The commands `text` is the start of. Anything after the name is a
 * message, and so is a slash with no command behind it. */
export function commandsFor(text: string): readonly Command[] {
  const typed = /^\/([a-z]*)$/i.exec(text)?.[1].toLowerCase();
  if (typed === undefined) return [];
  return COMMANDS.filter((command) => command.name.startsWith(typed));
}
