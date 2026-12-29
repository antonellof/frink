// What the Explore page knows of Hugging Face, asked once per visit.

import { useEffect, useState } from "react";
import { hubRepo, repoFiles, searchHub, type HubRepo, type HubSort, type RepoFiles } from "@/lib/hub";

const lists = new Map<string, HubRepo[]>();
const files = new Map<string, RepoFiles>();

/** Requests under way at once, for the file lists. */
const TOGETHER = 6;
/** While someone types. */
const PAUSE_MS = 300;

/** The repos for some words, or the one a link names. */
export function useHubSearch(query: string, link: string | null, sort: HubSort) {
  const key = link ? `=${link}` : `${sort} ${query}`;
  const [answer, setAnswer] = useState<{ key: string; repos?: HubRepo[]; error?: string } | null>(null);
  useEffect(() => {
    if (lists.has(key)) return;
    const stop = new AbortController();
    const timer = setTimeout(
      () => {
        (link ? hubRepo(link, stop.signal).then((r) => [r]) : searchHub(query, sort, stop.signal)).then(
          (repos) => {
            lists.set(key, repos);
            setAnswer({ key, repos });
          },
          (cause: Error) => {
            if (!stop.signal.aborted) setAnswer({ key, error: cause.message });
          },
        );
      },
      query || link ? PAUSE_MS : 0,
    );
    return () => {
      clearTimeout(timer);
      stop.abort();
    };
  }, [key, link, query, sort]);
  const repos = lists.get(key) ?? null;
  return { repos, error: !repos && answer?.key === key ? (answer.error ?? null) : null };
}

/** The files of each repo, filled in as they arrive. */
export function useRepoFiles(ids: readonly string[]): ReadonlyMap<string, RepoFiles> {
  const [, redraw] = useState(0);
  const key = ids.join(" ");
  useEffect(() => {
    const stop = new AbortController();
    const waiting = key.split(" ").filter((id) => id && !files.has(id));
    const next = async (): Promise<void> => {
      const id = waiting.shift();
      if (!id || stop.signal.aborted) return;
      try {
        files.set(id, await repoFiles(id, stop.signal));
        redraw((n) => n + 1);
      } catch {
        /* its row stays without sizes; opening the page again asks again */
      }
      return next();
    };
    for (let i = 0; i < TOGETHER; i++) void next();
    return () => stop.abort();
  }, [key]);
  return files;
}
