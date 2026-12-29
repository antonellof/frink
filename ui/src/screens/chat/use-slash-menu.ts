import { useState, type KeyboardEvent } from "react";
import { commandsFor, type Command } from "@/lib/commands";

/** The commands for what is typed, and the keys that pick one. */
export function useSlashMenu(text: string, run: (name: Command["name"]) => void) {
  const [at, setAt] = useState(0);
  const [closedFor, setClosedFor] = useState<string | null>(null);
  const commands = text === closedFor ? [] : commandsFor(text);
  const chosen = Math.min(at, commands.length - 1);

  const pick = (name: Command["name"]) => {
    setAt(0);
    run(name);
  };
  const onKeyDown = (event: KeyboardEvent) => {
    if (!commands.length || event.nativeEvent.isComposing) return;
    const step = { ArrowDown: 1, ArrowUp: commands.length - 1 }[event.key];
    if (step) setAt((chosen + step) % commands.length);
    else if (event.key === "Escape") setClosedFor(text);
    else if (event.key === "Enter" || event.key === "Tab") pick(commands[chosen].name);
    else return;
    event.preventDefault();
  };
  return { commands, chosen, pick, onKeyDown };
}
