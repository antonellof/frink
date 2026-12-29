import { useEffect, useState } from "react";
import { flushSync } from "react-dom";
import { NavLink, Outlet, useLocation, useNavigate, useParams } from "react-router";
import { BookOpen, Keyboard, PanelLeft, Settings, SquarePen, X } from "lucide-react";
import { DOCS_URL, SCREENS } from "@/lib/screens";
import { HealthPill } from "@/components/health-pill";
import { ConversationRail } from "@/components/conversation-rail";
import { FrinkWordmark } from "@/components/logo";
import { ShortcutsDialog } from "@/components/shortcuts";
import { ThemeSwitch } from "@/components/theme-switch";
import { useHealth } from "@/lib/use-health";
import { useSwipe } from "@/lib/use-swipe";
import { cn } from "@/lib/utils";

/** The management screens. Chat is the sidebar's main body, and Settings
 * the gear at its foot. */
function Nav({ onNavigate }: { onNavigate?: () => void }) {
  return (
    <nav aria-label="Screens" className="flex flex-col gap-0.5">
      {SCREENS.filter((s) => s.to !== "/ui/chat" && s.to !== "/ui/settings").map(({ to, label, icon: Icon }) => (
        <NavLink
          key={to}
          to={to}
          onClick={onNavigate}
          className={({ isActive }) =>
            cn(
              "group flex items-center gap-3 rounded-lg px-3 py-2 text-sm transition-colors",
              isActive
                ? "bg-inset font-medium text-ink"
                : "text-muted hover:bg-inset/60 hover:text-fg",
            )
          }
        >
          {({ isActive }) => (
            <>
              <Icon
                className={cn(
                  "size-4 shrink-0",
                  isActive ? "text-ink" : "text-faint group-hover:text-muted",
                )}
              />
              <span className="min-w-0 flex-1 truncate">{label}</span>
            </>
          )}
        </NavLink>
      ))}
    </nav>
  );
}

/** The one action that is not a screen: start over. Lit only on a NEW chat. */
function NewChatLink({ onNavigate }: { onNavigate?: () => void }) {
  const location = useLocation();
  const { conversationId } = useParams();
  const onNewChat = location.pathname.startsWith("/ui/chat") && !conversationId;
  return (
    <NavLink
      to="/ui/chat"
      onClick={onNavigate}
      className={cn(
        "flex items-center gap-3 rounded-lg px-3 py-2 text-sm transition-colors",
        onNewChat ? "bg-inset font-medium text-ink" : "text-fg hover:bg-inset/60",
      )}
    >
      <SquarePen className="size-4 shrink-0" />
      <span>New chat</span>
    </NavLink>
  );
}

const footLink = "rounded-md p-1.5 text-faint hover:bg-inset hover:text-fg";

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
  const navigate = useNavigate();
  const [drawer, setDrawer] = useState(false);
  const [hidden, setHidden] = useState(sidebarHidden);
  const [shortcuts, setShortcuts] = useState(false);

  useSwipe((direction) => {
    if (!isDesktop()) setDrawer(direction === "right");
  });

  const toggleSidebar = () => {
    setHidden(!hidden);
    rememberSidebar(!hidden);
  };

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (!(event.metaKey || event.ctrlKey) || event.altKey) return;
      const key = `${event.shiftKey ? "shift+" : ""}${event.key.toLowerCase()}`;
      const run = {
        "shift+o": () => {
          setDrawer(false);
          navigate("/ui/chat");
        },
        "shift+s": toggleSidebar,
        "/": () => setShortcuts((open) => !open),
        ",": () => {
          setDrawer(false);
          navigate("/ui/settings");
        },
        k: () => {
          // The box has to be on screen before it can take the focus.
          flushSync(() => {
            setHidden(false);
            rememberSidebar(false);
            if (!isDesktop()) setDrawer(true);
          });
          [...document.querySelectorAll<HTMLInputElement>("[data-search-chats]")]
            .find((box) => box.offsetParent)
            ?.focus();
        },
      }[key];
      if (!run) return;
      event.preventDefault();
      run();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const sidebar = (
    <div className="flex h-full flex-col gap-3 p-3">
      <div className="flex items-center justify-between px-1 pt-1">
        <FrinkWordmark />
        <button
          type="button"
          onClick={() => setDrawer(false)}
          className="rounded-md p-1 text-faint hover:bg-inset hover:text-fg md:hidden"
          aria-label="Close navigation"
        >
          <X className="size-4" />
        </button>
        <button
          type="button"
          onClick={toggleSidebar}
          className="hidden rounded-md p-1 text-faint hover:bg-inset hover:text-fg md:block"
          aria-label="Hide the sidebar"
          title="Hide the sidebar"
        >
          <PanelLeft className="size-4" />
        </button>
      </div>
      <NewChatLink onNavigate={() => setDrawer(false)} />
      <Nav onNavigate={() => setDrawer(false)} />
      <div className="border-t border-line" />
      <ConversationRail onNavigate={() => setDrawer(false)} />
      <div className="mt-auto space-y-2 border-t border-line pt-3">
        <HealthPill state={health} />
        <div className="flex items-center gap-0.5">
          <ThemeSwitch />
          <span className="flex-1" />
          <a
            href={DOCS_URL}
            target="_blank"
            rel="noreferrer"
            className={footLink}
            aria-label="Documentation"
            title="Documentation"
          >
            <BookOpen className="size-4" />
          </a>
          <NavLink
            to="/ui/settings"
            onClick={() => setDrawer(false)}
            className={({ isActive }) => cn(footLink, isActive && "bg-inset text-ink")}
            aria-label="Settings"
            title="Settings"
          >
            <Settings className="size-4" />
          </NavLink>
          <button
            type="button"
            onClick={() => setShortcuts(true)}
            className="hidden rounded-md p-1.5 text-faint hover:bg-inset hover:text-fg md:block"
            aria-label="Keyboard shortcuts"
            title="Keyboard shortcuts"
          >
            <Keyboard className="size-4" />
          </button>
        </div>
      </div>
    </div>
  );

  return (
    <div className="flex h-dvh w-full overflow-hidden bg-bg pt-[env(safe-area-inset-top)] pr-[env(safe-area-inset-right)] pb-[env(safe-area-inset-bottom)] pl-[env(safe-area-inset-left)]">
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:absolute focus:top-3 focus:left-3 focus:z-50 focus:rounded-lg focus:bg-raised focus:px-3 focus:py-2 focus:text-sm focus:shadow-pop"
      >
        Skip to content
      </a>

      {/* Desktop sidebar, or the strip that brings it back */}
      {hidden ? (
        <aside className="hidden w-12 shrink-0 flex-col items-center gap-1 border-r border-line bg-sunken py-3 md:flex">
          <button
            type="button"
            onClick={toggleSidebar}
            className="rounded-md p-2 text-muted hover:bg-inset hover:text-fg"
            aria-label="Show the sidebar"
            title="Show the sidebar"
          >
            <PanelLeft className="size-4" />
          </button>
          <NavLink
            to="/ui/chat"
            end
            className="rounded-md p-2 text-muted hover:bg-inset hover:text-fg"
            aria-label="New chat"
            title="New chat"
          >
            <SquarePen className="size-4" />
          </NavLink>
        </aside>
      ) : (
        <aside className="hidden w-64 shrink-0 border-r border-line bg-sunken md:block">
          {sidebar}
        </aside>
      )}

      {/* Mobile drawer */}
      {drawer ? (
        <div className="fixed inset-0 z-40 md:hidden">
          <button
            type="button"
            aria-label="Close navigation"
            className="absolute inset-0 bg-black/40"
            onClick={() => setDrawer(false)}
          />
          <aside className="animate-in slide-in-from-left absolute inset-y-0 left-0 w-72 border-r border-line bg-sunken pt-[env(safe-area-inset-top)] pb-[env(safe-area-inset-bottom)] shadow-pop">
            {sidebar}
          </aside>
        </div>
      ) : null}

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex h-12 shrink-0 items-center gap-2 border-b border-line bg-raised/80 px-3 backdrop-blur md:hidden">
          <button
            type="button"
            onClick={() => setDrawer(true)}
            className="rounded-md p-1.5 text-muted hover:bg-inset hover:text-fg"
            aria-label="Open navigation"
          >
            <PanelLeft className="size-4" />
          </button>
          <FrinkWordmark />
        </header>

        <main id="main" tabIndex={-1} className="min-h-0 flex-1 overflow-hidden">
          <Outlet context={health} />
        </main>
      </div>
      <ShortcutsDialog open={shortcuts} onOpenChange={setShortcuts} />
    </div>
  );
}
