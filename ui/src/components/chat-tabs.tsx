import { useEffect, useRef, useState, useSyncExternalStore, type ReactNode } from "react";
import * as Popover from "@radix-ui/react-popover";
import { ArrowRightToLine, ListX, Loader2, Plus, Square, SquarePen, X } from "lucide-react";
import { Link, useNavigate } from "react-router";
import { chatPath, chatTabs, closeTabs, keepTabs, onTabsChange, openTab } from "@/lib/chat-tabs";
import { conversationLabel } from "@/lib/conversations";
import { NEW_CHAT } from "@/lib/drafts";
import { MOD } from "@/lib/screens";
import { useConversationList } from "@/lib/use-conversations";
import { cn } from "@/lib/utils";
import { background } from "@/screens/chat/runs";

const ACTION = "relative grid size-5 shrink-0 place-items-center rounded-sm text-muted hover:bg-line hover:text-fg [&_svg]:size-3.5";
const ITEM =
  "flex w-full items-center gap-2.5 rounded-lg px-2.5 py-1.5 text-left text-sm hover:bg-inset disabled:pointer-events-none disabled:opacity-50 [&_svg]:size-3.5 [&_svg]:shrink-0";

/** The open chats, once there is more than one. `active` is the one the
 * address names. */
export function ChatTabs({ active }: { active: string }) {
  const { ids } = useSyncExternalStore(onTabsChange, chatTabs);
  return ids.length > 1 ? <Row ids={ids} active={active} /> : null;
}

function Row({ ids, active }: { ids: readonly string[]; active: string }) {
  const { mode, summaries } = useConversationList();
  const answering = useSyncExternalStore(background.subscribe, background.running);
  const navigate = useNavigate();
  const row = useRef<HTMLDivElement>(null);
  const isKnown = mode === "server";

  useEffect(() => {
    if (isKnown) keepTabs(new Set(summaries.map((entry) => entry.id)));
  }, [isKnown, summaries]);

  const nameOf = (id: string) => {
    const entry = summaries.find((one) => one.id === id);
    return id === NEW_CHAT ? "New chat" : entry ? conversationLabel(entry) : "Chat";
  };

  // A tab that was added, gone to or given a name is brought into sight.
  const activeName = nameOf(active);
  useEffect(() => {
    row.current?.querySelector("[data-active]")?.scrollIntoView({ block: "nearest", inline: "center" });
  }, [active, activeName, ids.length, isKnown]);

  // Their names are not here yet.
  if (!isKnown) return null;

  const close = (gone: readonly string[]) => {
    const next = closeTabs(gone);
    if (gone.includes(active)) navigate(next);
  };
  return (
    <nav aria-label="Open chats" className="flex shrink-0 items-center gap-1 px-2 pt-2">
      <div
        ref={row}
        // A wheel that only turns one way still moves the row.
        onWheel={(e) => {
          if (!e.deltaX) e.currentTarget.scrollLeft += e.deltaY;
        }}
        className="flex min-w-0 items-center gap-1 overflow-x-auto [scrollbar-width:none]"
      >
        {ids.map((id, at) => (
          <Tab
            key={id}
            id={id}
            name={nameOf(id)}
            isActive={id === active}
            isAnswering={answering.has(id)}
            onClose={() => close([id])}
            onCloseOthers={() => close(ids.filter((other) => other !== id))}
            onCloseRight={at < ids.length - 1 ? () => close(ids.slice(at + 1)) : null}
          />
        ))}
      </div>
      {ids.includes(NEW_CHAT) ? null : (
        <button
          type="button"
          aria-label="New chat"
          className="grid size-8 shrink-0 place-items-center rounded-lg text-muted hover:bg-inset hover:text-fg"
          onClick={() => {
            openTab(NEW_CHAT);
            navigate(chatPath(NEW_CHAT));
          }}
        >
          <Plus className="size-4" />
        </button>
      )}
    </nav>
  );
}

function Tab({
  id,
  name,
  isActive,
  isAnswering,
  onClose,
  onCloseOthers,
  onCloseRight,
}: {
  id: string;
  name: string;
  isActive: boolean;
  /** An answer goes on in it, out of sight. */
  isAnswering: boolean;
  onClose: () => void;
  onCloseOthers: () => void;
  /** Null for the last one. */
  onCloseRight: (() => void) | null;
}) {
  const [menu, setMenu] = useState(false);
  const item = (icon: ReactNode, label: string, run: (() => void) | null) => (
    <button
      type="button"
      className={ITEM}
      disabled={!run}
      onClick={() => {
        setMenu(false);
        run?.();
      }}
    >
      {icon}
      {label}
    </button>
  );
  return (
    <Popover.Root open={menu} onOpenChange={setMenu}>
      <Popover.Anchor asChild>
        <div
          data-active={isActive || undefined}
          onContextMenu={(e) => {
            e.preventDefault();
            setMenu(true);
          }}
          // The middle button would scroll the row.
          onMouseDown={(e) => e.button === 1 && e.preventDefault()}
          onAuxClick={(e) => {
            if (e.button !== 1) return;
            e.preventDefault();
            onClose();
          }}
          className={cn(
            "relative flex h-8 max-w-52 shrink-0 items-center gap-1.5 rounded-lg border pr-1.5 text-sm",
            isAnswering ? "pl-1.5" : "pl-3",
            isActive ? "border-line bg-inset text-fg" : "border-transparent text-muted hover:bg-inset/60 hover:text-fg",
          )}
        >
          <Link
            to={chatPath(id)}
            aria-current={isActive ? "page" : undefined}
            aria-label={name}
            title={name}
            draggable={false}
            className="absolute inset-0 rounded-lg"
          />
          {isAnswering ? (
            <button
              type="button"
              aria-label="An answer is being written. Stop it"
              className={cn(ACTION, "group/stop")}
              onClick={() => background.stop(id)}
            >
              <Loader2 className="animate-spin group-hover/stop:hidden" />
              <Square className="hidden fill-current group-hover/stop:block" />
            </button>
          ) : null}
          {id === NEW_CHAT ? <SquarePen className="pointer-events-none relative size-3.5 shrink-0" /> : null}
          <span className="pointer-events-none relative truncate">{name}</span>
          <button
            type="button"
            aria-label={`Close the tab ${name}`}
            title={isActive ? `Close the tab (${MOD} ⇧ X)` : "Close the tab"}
            className={ACTION}
            onClick={onClose}
          >
            <X />
          </button>
        </div>
      </Popover.Anchor>
      <Popover.Portal>
        <Popover.Content
          align="start"
          sideOffset={4}
          collisionPadding={12}
          className="z-50 w-60 rounded-xl border border-line bg-raised p-1 shadow-pop data-[state=open]:animate-in data-[state=open]:fade-in-0"
        >
          {isAnswering ? item(<Square />, "Stop the answer", () => background.stop(id)) : null}
          {item(<X />, "Close the tab", onClose)}
          {item(<ListX />, "Close the other tabs", onCloseOthers)}
          {item(<ArrowRightToLine />, "Close the tabs to the right", onCloseRight)}
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
  );
}
