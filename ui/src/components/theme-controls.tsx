import { useSyncExternalStore } from "react";
import { Select } from "@/components/ui/select";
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
    <Select
      id={id}
      value={chosen}
      onChange={(e) => setTheme(e.target.value as Theme)}
      className="w-full"
    >
      <option value="system">System</option>
      <option value="light">Light</option>
      <option value="dark">Dark</option>
    </Select>
  );
}
