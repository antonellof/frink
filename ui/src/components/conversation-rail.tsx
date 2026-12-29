import { useMemo, useState } from "react";
import { useNavigate, useParams } from "react-router";
import { Search } from "lucide-react";
import { ConversationRow } from "@/components/conversation-row";
import { LibraryMenu, SelectionBar } from "@/components/library-menu";
import { conversationLabel } from "@/lib/conversations";
import {
  recencyBucket,
  useConversationList,
  type RecencyBucket,
} from "@/lib/use-conversations";

const BUCKETS: RecencyBucket[] = ["Today", "Yesterday", "Previous 7 days", "Older"];

/**
 * The chat library: a search box and every saved
 * conversation grouped by when it was last touched, the way every
 * chat client lays its left rail out. Lives in the shell rather than
 * the chat header so it is there on every screen and never competes
 * with the model picker for the header.
 *
 * Deleting the conversation that is open sends the chat back to a new
 * one: the URL is the only thing that says which conversation is open,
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

  const removeAll = async (ids: string[]) => {
    const gone = await list.removeAll(ids);
    if (conversationId && ids.slice(0, gone).includes(conversationId)) navigate("/ui/chat");
  };

  const groups = useMemo(() => {
    const needle = query.trim().toLowerCase();
    const by = new Map<RecencyBucket, typeof summaries>();
    for (const entry of summaries) {
      if (needle && !conversationLabel(entry).toLowerCase().includes(needle)) {
        continue;
      }
      const bucket = recencyBucket(entry.updated_at, now);
      by.set(bucket, [...(by.get(bucket) ?? []), entry]);
    }
    return BUCKETS.filter((b) => by.has(b)).map((b) => ({
      bucket: b,
      entries: by.get(b)!,
    }));
  }, [summaries, query, now]);

  return (
    <div className="flex min-h-0 flex-1 flex-col gap-2">
      {list.mode !== "unsupported" ? (
        <>
          <div className="flex items-center justify-between pt-1 pr-1.5 pl-2.5">
            <p className="text-2xs font-medium tracking-wide text-faint uppercase">Chats</p>
            <LibraryMenu
              count={summaries.length}
              onSelect={() => setPicked(new Set())}
              onExport={() => void list.downloadAll(summaries.map((entry) => entry.id))}
              onImport={(file) => void list.importFile(file)}
              onDelete={() => void removeAll(summaries.map((entry) => entry.id))}
            />
          </div>
          <div className="relative px-0.5">
            <Search className="pointer-events-none absolute top-1/2 left-3 size-3.5 -translate-y-1/2 text-faint" />
            <input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search chats"
              aria-label="Search chats"
              data-search-chats
              className="h-8 w-full rounded-lg border border-line bg-raised pr-2 pl-8 text-xs text-fg placeholder:text-faint focus:border-fg/30 focus:outline-none"
            />
          </div>

          <div className="min-h-0 flex-1 overflow-y-auto pr-0.5">
            {list.error ? (
              <p className="px-2.5 py-2 text-2xs text-err">{list.error}</p>
            ) : null}
            {list.mode === "checking" ? null : !summaries.length ? (
              <p className="px-2.5 py-2 text-2xs text-faint">
                No saved chats yet. One is created the first time you send a
                message.
              </p>
            ) : !groups.length ? (
              <p className="px-2.5 py-2 text-2xs text-faint">
                Nothing matches “{query}”.
              </p>
            ) : (
              groups.map(({ bucket, entries }) => (
                <div key={bucket} className="mb-2">
                  <p className="px-2.5 pt-2 pb-1 text-2xs font-medium text-faint">
                    {bucket}
                  </p>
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
                          onExport={() => void list.download(entry.id)}
                          onDelete={async () => {
                            const gone = await list.remove(entry.id);
                            if (gone && isActive) navigate("/ui/chat");
                          }}
                        />
                      );
                    })}
                  </ul>
                </div>
              ))
            )}
          </div>
          {picked ? (
            <SelectionBar
              ids={chosen}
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
