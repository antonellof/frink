import { useSyncExternalStore } from "react";
import * as Popover from "@radix-ui/react-popover";
import { Wrench } from "lucide-react";
import { Link } from "react-router";
import { Button } from "@/components/ui/button";
import { onPrefsChange, prefs } from "@/lib/prefs";
import { onToolChoice, setTool, toolChoice } from "@/lib/tool-choice";
import { cn } from "@/lib/utils";
import { BUILT_IN, ownTools } from "@/screens/chat/tool-runs";

/** Which tools the model is offered, and which stopped asking. */
export function ToolsMenu() {
  const choice = useSyncExternalStore(onToolChoice, toolChoice);
  useSyncExternalStore(onPrefsChange, prefs);
  const tools = [
    ...BUILT_IN,
    ...ownTools().map(({ function: f }) => ({
      name: f.name,
      label: f.name,
      about: f.description ?? "Your own tool: you give its result",
    })),
  ];
  const on = tools.filter((t) => choice.on.includes(t.name)).length;
  return (
    <Popover.Root>
      <Popover.Trigger asChild>
        <Button variant="ghost" size="sm" aria-label={`Tools, ${on} on`} className={cn(on && "text-ink")}>
          <Wrench />
          Tools{on ? ` · ${on}` : ""}
        </Button>
      </Popover.Trigger>
      <Popover.Portal>
        <Popover.Content
          align="start"
          side="top"
          sideOffset={8}
          className="z-50 w-80 space-y-1 rounded-xl border border-line bg-raised p-2 shadow-pop"
        >
          {tools.map((tool) => (
            <div key={tool.name} className="rounded-lg px-2 py-1.5 hover:bg-inset/60">
              <label className="flex items-start gap-2.5 text-sm">
                <input
                  type="checkbox"
                  className="mt-0.5 size-4 accent-ink"
                  checked={choice.on.includes(tool.name)}
                  onChange={(e) => setTool("on", tool.name, e.target.checked)}
                />
                <span className="min-w-0">
                  <span className="block font-medium">{tool.label}</span>
                  <span className="block text-xs text-faint">{tool.about}</span>
                </span>
              </label>
              {choice.always.includes(tool.name) ? (
                <Button
                  size="sm"
                  className="mt-1.5 ml-6.5"
                  onClick={() => setTool("always", tool.name, false)}
                >
                  Runs without asking. Ask again
                </Button>
              ) : null}
            </div>
          ))}
          <p className="border-t border-line px-2 pt-2 text-xs text-faint">
            Code is shown to you first, and runs when you allow it. The model has to be one that can call tools. Add your own in{" "}
            <Link to="/ui/settings" className="link">
              Settings
            </Link>
            .
          </p>
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
  );
}
