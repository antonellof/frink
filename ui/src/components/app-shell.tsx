import { useEffect, useState, type MouseEvent } from "react";
import { flushSync } from "react-dom";
import { matchPath, NavLink, Outlet, useLocation, useNavigate } from "react-router";
import { PanelLeftClose, Search, Settings, SquarePen, type LucideIcon } from "lucide-react";
import { ThemeButton } from "@/components/theme-controls";
import { MOD, SCREENS } from "@/lib/screens";
import { HealthPill } from "@/components/health-pill";
import { ChatTabs } from "@/components/chat-tabs";
import { ConversationRail } from "@/components/conversation-rail";
import { FrinkMark } from "@/components/logo";
import { SearchWindow } from "@/components/search-window";
import { SettingsWindow } from "@/components/settings-window";
import { ShortcutsDialog } from "@/components/shortcuts";
import { chatPath, chatTabs, closeTabs, followRoute, hasTabs, openTab, stepped } from "@/lib/chat-tabs";
import { NEW_CHAT } from "@/lib/drafts";
import { sendChatCommand, type ChatCommand } from "@/lib/chat-commands";
import { Tooltips } from "@/components/ui/tooltips";
import { useAgentsOffer } from "@/lib/use-agents";
import { useHealth } from "@/lib/use-health";
import { useSwipe } from "@/lib/use-swipe";
import { cn } from "@/lib/utils";

const ROW =
  "group/row flex w-full items-center gap-2.5 rounded-lg px-2 py-2 text-left text-sm hover:bg-inset [&_svg]:size-4 [&_svg]:shrink-0";

/** The keys of a row, shown while it is pointed at. */
function Keys({ children }: { children: string }) {
  return (
    <kbd className="ml-auto font-sans text-xs text-faint opacity-0 group-hover/row:opacity-100 max-md:hidden">
      {children}
    </kbd>
  );
}

/** Beside the others, once there is a row of tabs. */
const inItsTab = () => {
  if (hasTabs()) openTab(NEW_CHAT);
};

/** The one action that is not a screen: start over. Lit only on a NEW chat. */
function NewChatLink({ onNavigate }: { onNavigate: () => void }) {
  const navigate = useNavigate();
  const start = (event: MouseEvent, asTab: boolean) => {
    if (asTab) {
      event.preventDefault();
      openTab(NEW_CHAT);
      navigate(chatPath(NEW_CHAT));
    } else inItsTab();
    onNavigate();
  };
  return (
    <NavLink
      to={chatPath(NEW_CHAT)}
      end
      onClick={(e) => start(e, e.metaKey || e.ctrlKey)}
      onAuxClick={(e) => e.button === 1 && start(e, true)}
      className={ROW}
    >
      <SquarePen />
      New chat
      <Keys>{`${MOD} ⇧ O`}</Keys>
    </NavLink>
  );
}

/** `off`: why there is nothing on it yet. Dimmed and not dead: the page says
 * the same, where there is no pointer. */
function ScreenLink({
  screen: { to, label, icon: Icon },
  onNavigate,
  off,
}: {
  screen: (typeof SCREENS)[number];
  onNavigate: () => void;
  off?: string;
}) {
  return (
    <NavLink
      to={to}
      onClick={onNavigate}
      title={off}
      className={({ isActive }) => cn(ROW, isActive && "bg-inset", off !== undefined && "text-faint")}
    >
      <Icon />
      {label}
    </NavLink>
  );
}

const SIDEBAR_KEY = "frink.studio.sidebar";

function sidebarHidden(): boolean {
  try {
    return localStorage.getItem(SIDEBAR_KEY) === "hidden";
  } catch {
    return false;
  }
}

function rememberSidebar(hidden: boolean) {
  try {
    if (hidden) localStorage.setItem(SIDEBAR_KEY, "hidden");
    else localStorage.removeItem(SIDEBAR_KEY);
  } catch {
    /* private browsing: it applies until the tab closes */
  }
}

/** Tailwind's `md`: where the sidebar stops being a drawer. */
const isDesktop = () => window.matchMedia("(min-width: 48rem)").matches;

export function AppShell() {
  const health = useHealth();
  const agents = useAgentsOffer(!!health.health);
  const navigate = useNavigate();
  const [drawer, setDrawer] = useState(false);
  const [hidden, setHidden] = useState(sidebarHidden);
  const [shortcuts, setShortcuts] = useState(false);
  const [searching, setSearching] = useState(false);
  const location = useLocation();
  // `#settings`, `#settings/<section>`, or that and `/<setting>`.
  const [, open, section, target] = /^#(settings)(?:\/(\w+)(?:\/(\w+))?)?$/.exec(location.hash) ?? [];
  const showSettings = (hash: string, replace = false) =>
    navigate({ pathname: location.pathname, search: location.search, hash }, { replace });

  /** The tab the address names; null on a screen that is not a chat. */
  const chat = matchPath("/ui/chat/:id?", location.pathname);
  const tab = chat && (chat.params.id ?? NEW_CHAT);
  useEffect(() => {
    if (tab) followRoute(tab);
  }, [tab]);

  useSwipe((direction) => {
    if (!isDesktop()) setDrawer(direction === "right");
  });

  const toggleSidebar = () => {
    setHidden(!hidden);
    rememberSidebar(!hidden);
  };

  /** At once: what is asked of it next has to find it on the screen. */
  const showSidebar = () =>
    flushSync(() => {
      setHidden(false);
      rememberSidebar(false);
      if (!isDesktop()) setDrawer(true);
    });
  const newChat = () => {
    setDrawer(false);
    inItsTab();
    navigate(chatPath(NEW_CHAT));
  };
  const search = () => {
    setDrawer(false);
    setSearching(true);
  };
  const onRow = (command: ChatCommand) => {
    showSidebar();
    sendChatCommand(command);
  };

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (!(event.metaKey || event.ctrlKey)) return;
      if (event.altKey) {
        // By place: with Alt these keys write something else.
        const by = ({ BracketLeft: -1, BracketRight: 1 } as const)[event.code];
        const next = by && event.shiftKey && hasTabs() ? stepped(chatTabs(), by) : null;
        if (!next) return;
        event.preventDefault();
        return navigate(chatPath(next));
      }
      const key = `${event.shiftKey ? "shift+" : ""}${event.key.toLowerCase()}`;
      const run = {
        "shift+o": newChat,
        "shift+x": () => {
          // A new chat by itself has nothing to close.
          if (tab && (tab !== NEW_CHAT || hasTabs())) navigate(closeTabs([tab]));
        },
        "shift+s": toggleSidebar,
        "shift+e": () => onRow("rename"),
        "shift+d": () => onRow("delete"),
        "shift+m": () =>
          location.pathname.startsWith("/ui/chat") ? sendChatCommand("models") : navigate("/ui/models"),
        "/": () => setShortcuts((open) => !open),
        ",": () => {
          setDrawer(false);
          if (!open) showSettings("settings");
        },
        // Held down, it would flicker.
        k: () => event.repeat || (searching ? setSearching(false) : search()),
      }[key];
      if (!run) return;
      event.preventDefault();
      run();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const closeDrawer = () => setDrawer(false);
  const logo = (label: string, onClick: () => void) => (
    <button
      type="button"
      onClick={onClick}
      aria-label={label}
      title={label}
      className="grid size-9 shrink-0 place-items-center rounded-full hover:bg-inset"
    >
      <FrinkMark className="size-5" />
    </button>
  );
  const icon = (label: string, Icon: LucideIcon, onClick: () => void) => (
    <button
      type="button"
      onClick={onClick}
      aria-label={label}
      className="grid size-9 shrink-0 place-items-center rounded-full hover:bg-inset"
    >
      <Icon className="size-4" />
    </button>
  );
  const sidebar = (
    <>
      <div className="flex items-center justify-between px-1">
        <span className="grid size-9 place-items-center">
          <FrinkMark className="size-5" />
        </span>
        <button
          type="button"
          onClick={isDesktop() ? toggleSidebar : closeDrawer}
          aria-label="Close the sidebar"
          title={`Close the sidebar (${MOD} ⇧ S)`}
          className="grid size-9 shrink-0 place-items-center rounded-full hover:bg-inset"
        >
          <PanelLeftClose className="size-4" />
        </button>
      </div>
      <div className="mt-4 px-2">
        <NewChatLink onNavigate={closeDrawer} />
        <button type="button" className={ROW} onClick={search}>
          <Search />
          Search
          <Keys>{`${MOD} K`}</Keys>
        </button>
        {SCREENS.filter((s) => s.to === "/ui/sessions").map((screen) => (
          <ScreenLink
            key={screen.to}
            screen={screen}
            onNavigate={closeDrawer}
            off={agents.state === "off" ? agents.why : undefined}
          />
        ))}
      </div>
      <ConversationRail onNavigate={closeDrawer} />
      <nav aria-label="Screens" className="px-2 pt-2">
        {SCREENS.filter((s) => s.to !== "/ui/chat" && s.to !== "/ui/sessions").map((screen) => (
          <ScreenLink key={screen.to} screen={screen} onNavigate={closeDrawer} />
        ))}
        <div className="flex items-center gap-1">
          <button
            type="button"
            className={ROW}
            onClick={() => {
              closeDrawer();
              showSettings("settings");
            }}
          >
            <Settings />
            Settings
            <Keys>{`${MOD} ,`}</Keys>
          </button>
          <ThemeButton />
        </div>
        <HealthPill state={health} />
      </nav>
    </>
  );
  // In a low window it scrolls whole: the chats alone would have no room.
  const panel = "flex flex-col rounded-2xl border border-line bg-panel py-2 shadow-pop low:overflow-y-auto";

  return (
    <div className="flex h-dvh w-full overflow-hidden bg-bg pt-[env(safe-area-inset-top)] pr-[env(safe-area-inset-right)] pb-[env(safe-area-inset-bottom)] pl-[env(safe-area-inset-left)]">
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:absolute focus:top-3 focus:left-3 focus:z-50 focus:rounded-lg focus:bg-raised focus:px-3 focus:py-2 focus:text-sm focus:shadow-pop"
      >
        Skip to content
      </a>

      {/* On a wide screen: the panel, or the logo that brings it back. */}
      {hidden ? (
        <aside className="hidden w-14 shrink-0 flex-col items-center justify-between py-4 md:flex">
          <div className="flex flex-col items-center gap-1">
            {logo("Open the sidebar", toggleSidebar)}
            {icon("New chat", SquarePen, newChat)}
            {icon("Search", Search, search)}
          </div>
          <ThemeButton />
        </aside>
      ) : (
        <aside className={cn(panel, "my-2 ml-2 hidden w-72 shrink-0 md:flex")}>{sidebar}</aside>
      )}

      {/* On a narrow one: a drawer over the page. */}
      {drawer ? (
        <div className="fixed inset-0 z-40 md:hidden">
          <button
            type="button"
            aria-label="Close the sidebar"
            className="absolute inset-0 bg-black/40"
            onClick={closeDrawer}
          />
          <aside
            className={cn(
              panel,
              "animate-in slide-in-from-left absolute top-[calc(0.5rem+env(safe-area-inset-top))] bottom-[calc(0.5rem+env(safe-area-inset-bottom))] left-2 w-72",
            )}
          >
            {sidebar}
          </aside>
        </div>
      ) : null}

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex shrink-0 items-center justify-between px-2 pt-2 md:hidden">
          {logo("Open the sidebar", () => setDrawer(true))}
          <NavLink
            to={chatPath(NEW_CHAT)}
            end
            onClick={inItsTab}
            className="grid size-9 place-items-center rounded-full hover:bg-inset"
            aria-label="New chat"
          >
            <SquarePen className="size-4" />
          </NavLink>
        </header>

        {tab ? <ChatTabs active={tab} /> : null}
        <main id="main" tabIndex={-1} className="min-h-0 flex-1 overflow-hidden outline-none">
          <Outlet context={health} />
        </main>
      </div>
      <SettingsWindow
        section={open ? (section ?? "general") : null}
        target={target}
        onSection={(id) => showSettings(`settings/${id}`, true)}
        onClose={() => showSettings("", true)}
        loadedModel={health.health?.model?.id ?? null}
        onShortcuts={() => setShortcuts(true)}
      />
      <SearchWindow open={searching} onOpenChange={setSearching} onNewChat={newChat} />
      <ShortcutsDialog open={shortcuts} onOpenChange={setShortcuts} />
      <Tooltips />
    </div>
  );
}
