import { useCallback, useEffect, useState } from "react";
import { ApiError } from "./api.ts";
import {
  CONVERSATIONS_CHANGED,
  deleteConversation,
  fileConversation,
  getConversation,
  listConversations,
  updateConversation,
  type ConversationSummary,
  type Filing,
} from "./conversations.ts";
import { chatToLines, type ChatFromFile } from "./chat-file.ts";
import { readChats, storeChat } from "./chat-import.ts";
import { saveText } from "./download.ts";
import { conversationToMarkdown, exportName } from "./export-chat.ts";

/** Re-read this often even when nothing here wrote: another client may have. */
const REFRESH_MS = 30_000;

export type ConversationList = {
  /** `"checking"` until the first answer; `"unsupported"` when the server has no store. */
  mode: "checking" | "server" | "unsupported";
  summaries: ConversationSummary[];
  /** When `summaries` was read (ms); the clock recency buckets are drawn against. */
  fetchedAt: number;
  error: string | null;
  refresh: () => void;
  /** Whether it was removed; `error` says why not. */
  remove: (id: string) => Promise<boolean>;
  rename: (id: string, title: string) => Promise<boolean>;
  /** Pin, archive or group a chat. */
  file: (id: string, filing: Filing) => Promise<boolean>;
  /** The same for several; how many. */
  fileAll: (ids: readonly string[], filing: Filing) => Promise<number>;
  /** Save the conversation as a Markdown file. */
  download: (id: string) => Promise<boolean>;
  /** Save conversations as one file that `readFile` reads. */
  downloadAll: (ids: readonly string[]) => Promise<boolean>;
  /** How many were deleted; `error` says why the rest were not. */
  removeAll: (ids: readonly string[]) => Promise<number>;
  /** The chats in a file, none of them added yet. */
  readFile: (file: File) => Promise<ChatFromFile[] | null>;
  /** Add chats read from a file; how many. */
  importChats: (chats: readonly ChatFromFile[]) => Promise<number>;
};

/**
 * The saved conversations, for a listing that lives OUTSIDE the chat
 * screen (the sidebar) and so cannot read the chat's own transcript
 * state.
 *
 * Reads on mount, whenever the store is written to from this tab
 * (`CONVERSATIONS_CHANGED`), and on a slow timer for writes from other
 * clients. A 404 on the listing means the server keeps no
 * conversations at all -- local-transcript mode -- and the section
 * hides rather than showing an empty library.
 */
export function useConversationList(): ConversationList {
  const [mode, setMode] = useState<ConversationList["mode"]>("checking");
  const [summaries, setSummaries] = useState<ConversationSummary[]>([]);
  const [fetchedAt, setFetchedAt] = useState(0);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(() => {
    listConversations()
      .then((list) => {
        setSummaries(list);
        setFetchedAt(Date.now());
        setMode("server");
        setError(null);
      })
      .catch((e: unknown) => {
        if (e instanceof ApiError && e.isMissingEndpoint) {
          setMode("unsupported");
          return;
        }
        setError((e as Error).message);
      });
  }, []);

  useEffect(() => {
    refresh();
    const onChange = () => refresh();
    window.addEventListener(CONVERSATIONS_CHANGED, onChange);
    const timer = setInterval(refresh, REFRESH_MS);
    return () => {
      window.removeEventListener(CONVERSATIONS_CHANGED, onChange);
      clearInterval(timer);
    };
  }, [refresh]);

  const attempt = async (run: () => Promise<unknown>) => {
    try {
      await run();
      setError(null);
      return true;
    } catch (e) {
      setError((e as Error).message);
      return false;
    }
  };

  /** One after the other, so the store is not asked for everything at once;
   * how many went through before one did not. */
  const each = async <T,>(items: readonly T[], run: (item: T) => Promise<unknown>) => {
    let done = 0;
    for (const item of items) {
      if (!(await attempt(() => run(item)))) break;
      done++;
    }
    return done;
  };

  return {
    mode,
    summaries,
    fetchedAt,
    error,
    refresh,
    remove: (id) => attempt(() => deleteConversation(id)),
    rename: (id, title) => attempt(() => updateConversation(id, { title })),
    file: (id, filing) => attempt(() => fileConversation(id, filing)),
    fileAll: (ids, filing) => each(ids, (id) => fileConversation(id, filing)),
    download: (id) =>
      attempt(async () => {
        const conversation = await getConversation(id);
        saveText(exportName(conversation), conversationToMarkdown(conversation));
      }),
    downloadAll: async (ids) => {
      const lines: string[] = [];
      const done = await each(ids, async (id) => lines.push(chatToLines(await getConversation(id))));
      // Never a file that looks whole and is not.
      if (done < ids.length) return false;
      saveText(`chats-${new Date().toISOString().slice(0, 10)}.jsonl`, lines.join(""), "application/jsonl");
      return true;
    },
    removeAll: (ids) => each(ids, deleteConversation),
    readFile: async (file) => {
      let chats: ChatFromFile[] | null = null;
      await attempt(async () => (chats = await readChats(file)));
      return chats;
    },
    importChats: (chats) => each(chats, storeChat),
  };
}

/** Wait this long after a key: a search reads every chat on the server. */
const SEARCH_MS = 250;

/** What the server finds in messages for `query`, and whether it is still looking. */
export function useFoundConversations(query: string): { found: ConversationSummary[]; searching: boolean } {
  const [found, setFound] = useState<{ query: string; list: ConversationSummary[] } | null>(null);
  const words = query.trim();
  useEffect(() => {
    if (!words) return;
    let live = true;
    const timer = setTimeout(() => {
      listConversations(words).then(
        (list) => live && setFound({ query: words, list }),
        // The names are still searched.
        () => live && setFound({ query: words, list: NONE }),
      );
    }, SEARCH_MS);
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [words]);
  const here = found?.query === words ? found : null;
  return { found: here?.list ?? NONE, searching: !!words && !here };
}

const NONE: ConversationSummary[] = [];
