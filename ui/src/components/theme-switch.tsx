import { useSyncExternalStore } from "react";
import { Monitor, Moon, Sun } from "lucide-react";
import { onThemeChange, setTheme, theme, type Theme } from "@/lib/theme";
import { cn } from "@/lib/utils";

const CHOICES: { value: Theme; label: string; icon: typeof Sun }[] = [
  { value: "system", label: "Follow the system", icon: Monitor },
  { value: "light", label: "Light", icon: Sun },
  { value: "dark", label: "Dark", icon: Moon },
];

export function ThemeSwitch() {
  const chosen = useSyncExternalStore(onThemeChange, theme);
  return (
    <div
      role="radiogroup"
      aria-label="Theme"
      className="inline-flex shrink-0 items-center rounded-md border border-line bg-raised p-0.5"
    >
      {CHOICES.map(({ value, label, icon: Icon }) => (
        <button
          key={value}
          type="button"
          role="radio"
          aria-checked={value === chosen}
          aria-label={label}
          title={label}
          onClick={() => setTheme(value)}
          className={cn(
            "rounded p-1 transition-colors",
            value === chosen ? "bg-inset text-fg" : "text-faint hover:text-fg",
          )}
        >
          <Icon className="size-3.5" />
        </button>
      ))}
    </div>
  );
}
