import { useSyncExternalStore } from "react";
import * as Popover from "@radix-ui/react-popover";
import { Wrench } from "lucide-react";
import { Link } from "react-router";
import { Button } from "@/components/ui/button";
import { changeServer, mcp, onMcpChange, toolKey } from "@/lib/mcp-servers";
import { onPrefsChange, prefs } from "@/lib/prefs";
import { onToolChoice, setTool, toolChoice } from "@/lib/tool-choice";
import { cn } from "@/lib/utils";
import { BUILT_IN, offeredTools, ownTools } from "@/screens/chat/tool-runs";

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
  const { servers, status } = useSyncExternalStore(onMcpChange, mcp);
  const on = offeredTools().length;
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
          className="z-50 max-h-[min(32rem,var(--radix-popover-content-available-height))] w-80 space-y-1 overflow-y-auto rounded-xl border border-line bg-raised p-2 shadow-pop"
        >
          {tools.map((tool) => (
            <Item
              key={tool.name}
              tool={tool}
              checked={choice.on.includes(tool.name)}
              onCheck={(to) => setTool("on", tool.name, to)}
              always={choice.always.includes(tool.name)}
              onAsk={() => setTool("always", tool.name, false)}
            />
          ))}
          {servers
            .filter((server) => server.on)
            .map((server) => {
              const now = status.get(server.id);
              return (
                <section key={server.id} aria-label={server.name} className="border-t border-line pt-2">
                  <h3 className="truncate px-2 text-2xs font-medium text-faint">{server.name}</h3>
                  {now?.state === "ready" ? (
                    now.tools.map((tool) => (
                      <Item
                        key={tool.name}
                        tool={{ label: tool.title ?? tool.name, about: tool.description ?? "" }}
                        checked={!server.off.includes(tool.name)}
                        onCheck={(to) =>
                          changeServer(server.id, {
                            off: to
                              ? server.off.filter((n) => n !== tool.name)
                              : [...server.off, tool.name],
                          })
                        }
                        always={choice.always.includes(toolKey(server, tool.name))}
                        onAsk={() => setTool("always", toolKey(server, tool.name), false)}
                      />
                    ))
                  ) : (
                    <p className="px-2 py-1.5 text-xs text-faint">
                      {now?.state === "failed" ? now.error : "Connecting…"}
                    </p>
                  )}
                </section>
              );
            })}
          <p className="border-t border-line px-2 pt-2 text-xs text-faint">
            A call is shown to you first, and runs when you allow it. The model has to be one that can call tools. Add your own in{" "}
            <Link to="/ui/settings" className="link">
              Settings
            </Link>
            , or a tool server on{" "}
            <Link to="/ui/connect" className="link">
              Connect
            </Link>
            .
          </p>
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
  );
}

/** One tool: offered or not, and whether it stopped asking. */
function Item({
  tool,
  checked,
  onCheck,
  always,
  onAsk,
}: {
  tool: { label: string; about: string };
  checked: boolean;
  onCheck: (to: boolean) => void;
  always: boolean;
  onAsk: () => void;
}) {
  return (
    <div className="rounded-lg px-2 py-1.5 hover:bg-inset/60">
      <label className="flex items-start gap-2.5 text-sm">
        <input
          type="checkbox"
          className="mt-0.5 size-4 shrink-0 accent-ink"
          checked={checked}
          onChange={(e) => onCheck(e.target.checked)}
        />
        <span className="min-w-0">
          <span className="block font-medium break-words">{tool.label}</span>
          <span className="line-clamp-2 text-xs break-words text-faint">{tool.about}</span>
        </span>
      </label>
      {always ? (
        <Button size="sm" className="mt-1.5 ml-6.5" onClick={onAsk}>
          Runs without asking. Ask again
        </Button>
      ) : null}
    </div>
  );
}
