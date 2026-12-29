import { useSyncExternalStore } from "react";
import { Moon, Sun } from "lucide-react";
import { onThemeChange, setTheme, shownTheme, theme, type Theme } from "@/lib/theme";

/** Light or dark at one press. Following the system again is in Settings. */
export function ThemeButton() {
  const next = useSyncExternalStore(onThemeChange, shownTheme) === "dark" ? "light" : "dark";
  const Icon = next === "light" ? Sun : Moon;
  return (
    <button
      type="button"
      onClick={() => setTheme(next)}
      aria-label={`Use the ${next} theme`}
      title={`Use the ${next} theme`}
      className="grid size-9 shrink-0 place-items-center rounded-full hover:bg-inset"
    >
      <Icon className="size-4" />
    </button>
  );
}

export function ThemeSelect({ id }: { id: string }) {
  const chosen = useSyncExternalStore(onThemeChange, theme);
  return (
    <select
      id={id}
      value={chosen}
      onChange={(e) => setTheme(e.target.value as Theme)}
      className="h-9 w-full rounded-lg border border-line bg-raised px-2.5 text-sm hover:border-line-strong"
    >
      <option value="system">System</option>
      <option value="light">Light</option>
      <option value="dark">Dark</option>
    </select>
  );
}
