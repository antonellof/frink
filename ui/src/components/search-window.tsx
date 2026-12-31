import { useEffect, useMemo, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import * as Dialog from "@radix-ui/react-dialog";
import { useLocation, useNavigate } from "react-router";
import {
  Archive,
  ArrowDown,
  ArrowLeft,
  ArrowUp,
  Boxes,
  ChevronDown,
  CornerDownLeft,
  Globe,
  Loader2,
  MessageSquare,
  Pin,
  Settings,
  SlidersHorizontal,
  SquarePen,
  X,
  type LucideIcon,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { getJson, routes, type Inventory } from "@/lib/api";
import { openTab } from "@/lib/chat-tabs";
import { MOD, SCREENS } from "@/lib/screens";
import { marked, NEW_CHAT_ACTION, searchSections, steppedRow, type Hit, type HitKind } from "@/lib/search";
import { useConversationList, useFoundConversations } from "@/lib/use-conversations";
import { cn } from "@/lib/utils";

const ICONS: Record<HitKind, LucideIcon> = {
  chat: MessageSquare,
  archived: Archive,
  message: MessageSquare,
  model: Boxes,
  setting: SlidersHorizontal,
  action: Settings,
  hub: Globe,
};

const PAGES = SCREENS.filter((screen) => screen.to !== "/ui/chat");
const ACTIONS = [
  { ...NEW_CHAT_ACTION, keys: `${MOD} ⇧ O` },
  { id: "settings", label: "Settings", to: "#settings", keys: `${MOD} ,` },
  ...PAGES.map(({ to, label }) => ({ id: to, label, to })),
];
const ACTION_ICONS = new Map<string, LucideIcon>([
  [NEW_CHAT_ACTION.id, SquarePen],
  ...PAGES.map(({ to, icon }): [string, LucideIcon] => [to, icon]),
]);

/** Everything one can go to, from the keyboard: chats by name and by what
 * was said in them, models, settings and pages. */
export function SearchWindow({
  open,
  onOpenChange,
  onNewChat,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onNewChat: () => void;
}) {
  return (
    <Dialog.Root open={open} onOpenChange={onOpenChange}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-50 bg-black/40 backdrop-blur-xs data-[state=open]:animate-in data-[state=open]:fade-in-0" />
        <SearchBody close={() => onOpenChange(false)} onNewChat={onNewChat} />
      </Dialog.Portal>
    </Dialog.Root>
  );
}

/** Mounted while it is open, so it starts empty every time. */
function SearchBody({ close, onNewChat }: { close: () => void; onNewChat: () => void }) {
  const navigate = useNavigate();
  const location = useLocation();
  const { summaries, mode, error } = useConversationList();
  const [models, setModels] = useState<Inventory["models"]>([]);
  const [now] = useState(Date.now);
  const [query, setQuery] = useState("");
  /** The section shown whole. */
  const [opened, setOpened] = useState<string | null>(null);
  const [at, setAt] = useState<string | null>(null);
  const list = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let live = true;
    getJson<Inventory>(routes.adminModels).then(
      (inventory) => live && setModels(inventory.models),
      () => {
        /* a server without a model list: the rest is still found */
      },
    );
    return () => {
      live = false;
    };
  }, []);

  const { found, searching } = useFoundConversations(query);
  const sections = useMemo(
    () => searchSections({ query, chats: summaries, found, models, actions: ACTIONS, now, opened }),
    [query, summaries, found, models, now, opened],
  );
  const more = (id: string) => `more:${id}`;
  // "Show more" is a row too, or the keyboard could not reach it.
  const rows = sections.flatMap((s) => [...s.hits.map((h) => h.id), ...(s.more ? [more(s.id)] : [])]);
  const lit = at !== null && rows.includes(at) ? at : (rows[0] ?? null);
  const domId = (row: string) => `search-row-${rows.indexOf(row)}`;

  const go = (hit: Hit, asTab = false) => {
    close();
    if (hit.id === NEW_CHAT_ACTION.id) return onNewChat();
    if (asTab && hit.chat) return openTab(hit.chat);
    navigate(hit.to.startsWith("#") ? { pathname: location.pathname, search: location.search, hash: hit.to } : hit.to);
  };
  const show = (section: string | null) => {
    const whole = sections.find((s) => s.id === section);
    // The first of those that were not shown.
    setAt(whole ? (whole.hits.at(-1)?.id ?? null) : null);
    setOpened(section);
  };

  const onKeyDown = (event: KeyboardEvent) => {
    if (event.nativeEvent.isComposing) return;
    const by = ({ ArrowDown: 1, ArrowUp: -1 } as Record<string, number>)[event.key];
    if (by) {
      event.preventDefault();
      const next = steppedRow(rows, lit, by);
      setAt(next);
      if (next) list.current?.querySelector(`#${domId(next)}`)?.scrollIntoView({ block: "nearest" });
    } else if (event.key === "Enter" && lit) {
      event.preventDefault();
      const section = sections.find((s) => more(s.id) === lit);
      if (section) return show(section.id);
      const hit = sections.flatMap((s) => s.hits).find((h) => h.id === lit);
      if (hit) go(hit, event.metaKey || event.ctrlKey);
    }
  };

  const row = (id: string, Icon: LucideIcon, onPress: (asTab: boolean) => void, children: ReactNode) => (
    <button
      key={id}
      type="button"
      role="option"
      id={domId(id)}
      aria-selected={id === lit}
      tabIndex={-1}
      onMouseMove={() => id !== lit && setAt(id)}
      onClick={(e) => onPress(e.metaKey || e.ctrlKey)}
      className={cn(
        "group/hit flex w-full items-center gap-3 rounded-lg px-2.5 py-2 text-left text-sm [&>svg]:size-4 [&>svg]:shrink-0 [&>svg]:text-muted",
        id === lit && "bg-inset",
      )}
    >
      <Icon />
      {children}
      <CornerDownLeft className={cn("max-md:hidden", id !== lit && "invisible")} />
    </button>
  );

  return (
    <Dialog.Content
      aria-describedby={undefined}
      onEscapeKeyDown={(e) => {
        if (!opened) return;
        e.preventDefault();
        show(null);
      }}
      className="fixed top-[max(1rem,10dvh)] left-1/2 z-50 flex h-[min(36rem,calc(100dvh-2rem))] w-[min(48rem,calc(100vw-2rem))] -translate-x-1/2 flex-col overflow-hidden rounded-2xl border border-line bg-bg shadow-pop outline-none data-[state=open]:animate-in data-[state=open]:fade-in-0 data-[state=open]:zoom-in-95 max-md:top-4 max-md:h-[calc(100dvh-2rem)] low:top-4"
    >
      <Dialog.Title className="sr-only">Search</Dialog.Title>
      <div className="flex shrink-0 items-center gap-2 border-b border-line px-5 py-3">
        <input
          autoFocus
          role="combobox"
          aria-expanded
          aria-controls="search-rows"
          aria-activedescendant={lit ? domId(lit) : undefined}
          aria-label="Search chats, models and settings"
          placeholder="Search"
          autoComplete="off"
          spellCheck={false}
          value={query}
          onChange={(e) => {
            setQuery(e.target.value);
            setOpened(null);
            setAt(null);
          }}
          onKeyDown={onKeyDown}
          className="h-9 min-w-0 flex-1 bg-transparent text-lg outline-none placeholder:text-faint"
        />
        {searching ? <Loader2 className="size-4 animate-spin text-faint" aria-label="Searching" /> : null}
        <Dialog.Close asChild>
          <Button variant="ghost" size="icon" aria-label="Close the search">
            <X />
          </Button>
        </Dialog.Close>
      </div>

      <div ref={list} id="search-rows" role="listbox" aria-label="Results" className="min-h-0 flex-1 space-y-3 overflow-y-auto p-2.5">
        {error ? <p className="px-2.5 pt-1 text-xs text-err">{error}</p> : null}
        {opened ? (
          <button
            type="button"
            onClick={() => show(null)}
            className="flex w-full items-center gap-3 rounded-lg px-2.5 py-2 text-left text-sm text-muted hover:bg-inset [&_svg]:size-4"
          >
            <ArrowLeft />
            All results
          </button>
        ) : null}
        {mode === "server" && !summaries.length && !query.trim() ? (
          <p className="px-2.5 pt-1 text-sm text-faint">No conversations yet</p>
        ) : null}
        {sections.map((section) => (
          <div key={section.id} role="group" aria-label={section.title}>
            <p className="px-2.5 pt-1 pb-1.5 text-xs text-muted" aria-hidden>
              {section.title}
            </p>
            {section.hits.map((hit) =>
              row(
                hit.id,
                (hit.kind === "action" && ACTION_ICONS.get(hit.id)) || ICONS[hit.kind],
                (asTab) => go(hit, asTab),
                <>
                  <span className="min-w-0 flex-1">
                    <span className="block truncate">
                      <bdi>{hit.label}</bdi>
                    </span>
                    {hit.snippet ? (
                      <span className="block truncate text-xs text-faint">
                        {marked(hit.snippet, query).map((piece, i) =>
                          piece.hit ? (
                            <mark key={i} className="bg-transparent font-medium text-fg">
                              {piece.text}
                            </mark>
                          ) : (
                            piece.text
                          ),
                        )}
                      </span>
                    ) : null}
                  </span>
                  {hit.pinned ? <Pin aria-label="Pinned" /> : null}
                  {hit.meta ? <span className="shrink-0 text-xs text-faint">{hit.meta}</span> : null}
                  {hit.keys ? (
                    <kbd className="shrink-0 font-sans text-xs text-faint max-md:hidden">{hit.keys}</kbd>
                  ) : null}
                </>,
              ),
            )}
            {section.more
              ? row(more(section.id), ChevronDown, () => show(section.id), (
                  <span className="flex-1 text-muted">Show {section.more} more</span>
                ))
              : null}
          </div>
        ))}
      </div>

      <div className="flex shrink-0 items-center gap-5 border-t border-line px-5 py-2.5 text-xs text-muted max-md:hidden">
        <Hint keys={["Esc"]}>{opened ? "Back" : "Close"}</Hint>
        <Hint keys={[<ArrowUp key="up" />, <ArrowDown key="down" />]}>Navigate</Hint>
        <span className="flex-1" />
        <Hint keys={[<CornerDownLeft key="enter" />]}>Open</Hint>
      </div>
    </Dialog.Content>
  );
}

function Hint({ keys, children }: { keys: ReactNode[]; children: string }) {
  return (
    <span className="flex items-center gap-1.5">
      {children}
      <span className="flex gap-1">
        {keys.map((key, i) => (
          <kbd
            key={i}
            className="grid h-5 min-w-5 place-items-center rounded border border-line px-1 font-sans text-2xs [&_svg]:size-3"
          >
            {key}
          </kbd>
        ))}
      </span>
    </span>
  );
}
