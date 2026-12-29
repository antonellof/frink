import { useState, type KeyboardEvent } from "react";

export type Picked = {
  id: string;
  label: string;
  what: string;
  /** The server it is from, for what is not Studio's own. */
  from?: string;
};

/** A list over the message box, and the keys that pick from it. `typed` is
 * what it is for: closed with Escape, it stays so until that changes. */
export function usePicker<T extends Picked>(typed: string, items: readonly T[], pick: (item: T) => void) {
  const [at, setAt] = useState(0);
  const [closedFor, setClosedFor] = useState<string | null>(null);
  const shown = typed === closedFor ? [] : items;
  const chosen = Math.min(at, shown.length - 1);

  const pickOne = (item: T) => {
    setAt(0);
    pick(item);
  };
  const onKeyDown = (event: KeyboardEvent) => {
    if (!shown.length || event.nativeEvent.isComposing || event.defaultPrevented) return;
    const step = { ArrowDown: 1, ArrowUp: shown.length - 1 }[event.key];
    if (step) setAt((chosen + step) % shown.length);
    else if (event.key === "Escape") setClosedFor(typed);
    else if ((event.key === "Enter" && !event.shiftKey) || event.key === "Tab") pickOne(shown[chosen]);
    else return;
    event.preventDefault();
  };
  return { items: shown, chosen, pick: pickOne, onKeyDown };
}
