import { useSyncExternalStore } from "react";
import { onThemeChange, setTheme, theme, type Theme } from "@/lib/theme";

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
