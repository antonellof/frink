import { useMemo, useState } from "react";
import { useNavigate, useParams } from "react-router";
import { ChevronRight, Search } from "lucide-react";
import { ConversationRow } from "@/components/conversation-row";
import { chatPath, chatTabs } from "@/lib/chat-tabs";
import { ImportWindow, type Offered } from "@/components/import-window";
import { LibraryMenu, SelectionBar } from "@/components/library-menu";
import { MOD } from "@/lib/screens";
import { foundChats, librarySections, type Section } from "@/lib/library";
import { useConversationList, useFoundConversations } from "@/lib/use-conversations";

/**
 * The chat library: a search box and every saved conversation, laid out
 * by `librarySections`. Lives in the shell rather than
 * the chat header so it is there on every screen and never competes
 * with the model picker for the header.
 *
 * Deleting the conversation that is open goes to the next tab, or to a new
 * chat: the URL is the only thing that says which conversation is open,
 * so that is one navigation, not a second piece of state.
 */
export function ConversationRail({ onNavigate }: { onNavigate?: () => void }) {
  const list = useConversationList();
  // `fetchedAt` is the clock the buckets are drawn against: a rail left
  // open overnight moves "Today" to "Yesterday" on its next refresh
  // rather than on every keystroke.
  const { summaries, fetchedAt: now } = list;
  const { conversationId } = useParams();
  const navigate = useNavigate();
  const [query, setQuery] = useState("");

  /** The chats ticked, while some are being selected. */
  const [picked, setPicked] = useState<ReadonlySet<string> | null>(null);
  // One deleted meanwhile, here or by another client, is no longer meant.
  const chosen = summaries.map((entry) => entry.id).filter((id) => picked?.has(id));

  /** Out of a chat that is deleted: its tab has closed. */
  const leave = () => navigate(chatPath(chatTabs().current));

  const removeAll = async (ids: string[]) => {
    const gone = await list.removeAll(ids);
    if (conversationId && ids.slice(0, gone).includes(conversationId)) leave();
  };

  /** What a file holds, while it is being looked through. */
  const [offered, setOffered] = useState<Offered | null>(null);
  const [fileOver, setFileOver] = useState(false);
  const offer = async (file: File) => {
    const chats = await list.readFile(file);
    if (chats) setOffered({ file: file.name, chats });
  };

  const found = useFoundConversations(query);
  const sections = useMemo<Section[]>(() => {
    if (!query.trim()) return librarySections(summaries, now);
    const entries = foundChats(summaries, found, query);
    return entries.length ? [{ kind: "found", label: "Found", entries }] : [];
  }, [summaries, found, query, now]);
  const groups = [...new Set(summaries.flatMap((entry) => entry.group ?? []))].sort();

  return (
    <div
      className="relative flex min-h-0 flex-1 flex-col px-2"
      onDragOver={(event) => {
        if (list.mode === "unsupported" || !event.dataTransfer.types.includes("Files")) return;
        event.preventDefault();
        setFileOver(true);
      }}
      onDragLeave={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setFileOver(false);
      }}
      onDrop={(event) => {
        setFileOver(false);
        const file = event.dataTransfer.files[0];
        if (list.mode === "unsupported" || !file) return;
        event.preventDefault();
        void offer(file);
      }}
    >
      {fileOver ? (
        <div className="pointer-events-none absolute inset-1 z-10 grid place-items-center rounded-xl border-2 border-dashed border-line-strong bg-bg/90 p-4 text-center text-sm font-medium">
          Drop a file of chats to import it
        </div>
      ) : null}
      {offered ? (
        <ImportWindow
          offered={offered}
          onClose={() => setOffered(null)}
          onImport={(chats) => {
            setOffered(null);
            void list.importChats(chats);
          }}
        />
      ) : null}
      {list.mode !== "unsupported" ? (
        <>
          {/* A row like New chat above it, that is the box itself. */}
          <label className="group/row flex items-center gap-2.5 rounded-lg px-2 py-2 text-sm focus-within:bg-inset hover:bg-inset">
            <Search className="size-4 shrink-0" />
            <input
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search"
              aria-label="Search chats"
              data-search-chats
              className="min-w-0 flex-1 bg-transparent outline-none placeholder:text-fg focus:placeholder:text-faint"
            />
            <kbd className="font-sans text-xs text-faint opacity-0 group-focus-within/row:hidden group-hover/row:opacity-100 max-md:hidden">
              {MOD} K
            </kbd>
          </label>
          <div className="mt-4 flex items-center justify-between px-2">
            <p className="text-sm font-semibold">Recent conversations</p>
            <LibraryMenu
              count={summaries.length}
              onSelect={() => setPicked(new Set())}
              onExport={() => void list.downloadAll(summaries.map((entry) => entry.id))}
              onImport={(file) => void offer(file)}
              onDelete={() => void removeAll(summaries.map((entry) => entry.id))}
            />
          </div>
          <div className="mt-1 min-h-0 flex-1 overflow-y-auto">
            {list.error ? (
              <p className="px-2.5 py-2 text-2xs text-err">{list.error}</p>
            ) : null}
            {list.mode === "checking" ? null : !summaries.length ? (
              <p className="py-6 text-center text-sm text-faint">No conversations yet</p>
            ) : !sections.length ? (
              <p className="px-2.5 py-2 text-2xs text-faint">
                Nothing matches “{query}”.
              </p>
            ) : (
              sections.map(({ kind, label, entries }) => (
                // Only the archive starts closed.
                <details key={`${kind}:${label}`} open={kind !== "archived"} className="group/section mb-2">
                  <summary className="flex cursor-pointer list-none items-center gap-1 px-2 pt-2 pb-1 text-2xs font-medium text-faint hover:text-fg">
                    <span className="truncate">{label}</span>
                    <ChevronRight className="size-3 shrink-0 opacity-0 transition group-open/section:rotate-90 group-hover/section:opacity-100 group-not-open/section:opacity-100" />
                  </summary>
                  <ul className="space-y-px">
                    {entries.map((entry) => {
                      const isActive = entry.id === conversationId;
                      return (
                        <ConversationRow
                          key={entry.id}
                          entry={entry}
                          ticked={picked?.has(entry.id)}
                          onTick={() => {
                            const next = new Set(picked);
                            if (!next.delete(entry.id)) next.add(entry.id);
                            setPicked(next);
                          }}
                          isActive={isActive}
                          onNavigate={onNavigate}
                          onRename={(title) => void list.rename(entry.id, title)}
                          groups={groups}
                          onFile={(filing) => void list.file(entry.id, filing)}
                          onExport={() => void list.download(entry.id)}
                          onDelete={async () => {
                            const gone = await list.remove(entry.id);
                            if (gone && isActive) leave();
                          }}
                        />
                      );
                    })}
                  </ul>
                </details>
              ))
            )}
          </div>
          {picked ? (
            <SelectionBar
              ids={chosen}
              allPinned={summaries.every((entry) => !picked.has(entry.id) || !!entry.pinned)}
              allArchived={summaries.every((entry) => !picked.has(entry.id) || !!entry.archived)}
              groups={groups}
              onFile={(filing) => void list.fileAll(chosen, filing)}
              onExport={() => void list.downloadAll(chosen)}
              onDelete={() => void removeAll(chosen).then(() => setPicked(null))}
              onDone={() => setPicked(null)}
            />
          ) : null}
        </>
      ) : (
        <p className="px-2.5 py-2 text-2xs text-faint">
          This server keeps no conversations; the transcript lives in this
          browser.
        </p>
      )}
    </div>
  );
}
