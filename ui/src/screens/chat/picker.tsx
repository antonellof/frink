import { useEffect, useRef } from "react";
import { cn } from "@/lib/utils";
import type { Picked } from "@/screens/chat/use-picker";

/** What can be picked, over the message box. */
export function Picker<T extends Picked>({
  name,
  items,
  chosen,
  pick,
}: {
  name: string;
  items: readonly T[];
  chosen: number;
  pick: (item: T) => void;
}) {
  const list = useRef<HTMLUListElement>(null);
  useEffect(() => {
    list.current?.children[chosen]?.scrollIntoView({ block: "nearest" });
  }, [chosen]);
  if (!items.length) return null;
  return (
    <ul ref={list} aria-label={name} className="mb-1 max-h-72 space-y-0.5 overflow-y-auto border-b border-line pb-1">
      {items.map((item, i) => (
        <li key={item.id}>
          <button
            type="button"
            tabIndex={-1}
            aria-current={i === chosen}
            onClick={() => pick(item)}
            className={cn(
              "flex w-full items-baseline gap-3 rounded-lg px-2 py-1.5 text-left text-sm hover:bg-inset",
              i === chosen && "bg-inset",
            )}
          >
            <span className="max-w-[50%] min-w-20 shrink-0 truncate font-mono text-xs">{item.label}</span>
            <span className="min-w-0 flex-1 truncate text-xs text-muted">{item.what}</span>
            {item.from ? <span className="max-w-32 shrink-0 truncate text-2xs text-faint">{item.from}</span> : null}
          </button>
        </li>
      ))}
    </ul>
  );
}
