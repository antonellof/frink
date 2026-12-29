import { cn } from "@/lib/utils";
import type { useSlashMenu } from "@/screens/chat/use-slash-menu";

export function SlashMenu({ commands, chosen, pick }: Omit<ReturnType<typeof useSlashMenu>, "onKeyDown">) {
  if (!commands.length) return null;
  return (
    <ul aria-label="Commands" className="mb-1 space-y-0.5 border-b border-line pb-1">
      {commands.map(({ name, what }, i) => (
        <li key={name}>
          <button
            type="button"
            tabIndex={-1}
            aria-current={i === chosen}
            onClick={() => pick(name)}
            className={cn(
              "flex w-full items-baseline gap-3 rounded-lg px-2 py-1.5 text-left text-sm hover:bg-inset",
              i === chosen && "bg-inset",
            )}
          >
            <span className="w-20 shrink-0 font-mono text-xs">/{name}</span>
            <span className="truncate text-xs text-muted">{what}</span>
          </button>
        </li>
      ))}
    </ul>
  );
}
