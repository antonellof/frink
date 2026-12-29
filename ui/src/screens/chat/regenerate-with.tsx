import { useEffect, useRef } from "react";
import * as Popover from "@radix-ui/react-popover";
import { useAui, useAuiState } from "@assistant-ui/react";
import { ChevronDown } from "lucide-react";
import { Button } from "@/components/ui/button";
import { fileKindOf } from "@/lib/model-files";
import { useModelsContext } from "@/screens/chat/use-models";

/** Load another model, then answer again with it. The first answer stays,
 * as the version before. */
export function RegenerateWith() {
  const aui = useAui();
  const { inventory, unsupported, loading, refresh, swap } = useModelsContext();
  const isRunning = useAuiState((s) => s.thread.isRunning);
  // Gone when another chat was opened while the model loaded.
  const here = useRef(true);
  useEffect(() => {
    here.current = true;
    return () => {
      here.current = false;
    };
  }, []);
  const others = (inventory?.models ?? []).filter(
    (m) => fileKindOf(m) === "model" && m.id !== inventory?.active,
  );
  if (unsupported) return null;

  return (
    <Popover.Root onOpenChange={(open) => open && void refresh()}>
      <Popover.Trigger asChild>
        <Button
          variant="ghost"
          size="iconSm"
          className="-ml-1 w-4"
          disabled={isRunning || !!loading}
          aria-label="Regenerate with another model"
          title="Regenerate with another model"
        >
          <ChevronDown className="size-3" />
        </Button>
      </Popover.Trigger>
      <Popover.Portal>
        <Popover.Content
          align="start"
          sideOffset={4}
          collisionPadding={12}
          className="z-50 w-[min(20rem,calc(100vw-1.5rem))] rounded-xl border border-line bg-raised p-1.5 shadow-pop"
        >
          <p className="px-2 py-1 text-2xs text-faint">Load a model and answer again</p>
          <ul className="max-h-64 overflow-y-auto">
            {others.map((entry) => (
              <li key={entry.id}>
                <Popover.Close asChild>
                  <button
                    type="button"
                    className="w-full truncate rounded-lg px-2 py-1.5 text-left font-mono text-xs hover:bg-inset"
                    onClick={async () => {
                      if ((await swap(entry.id)) && here.current) aui.message.reload();
                    }}
                  >
                    {entry.id}
                  </button>
                </Popover.Close>
              </li>
            ))}
          </ul>
          {inventory && !others.length ? (
            <p className="px-2 py-1 text-xs text-muted">There is no other model here.</p>
          ) : null}
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
  );
}
