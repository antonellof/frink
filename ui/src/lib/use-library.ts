// The server's models and downloads, kept current, and what can be done
// with them.

import { useCallback, useEffect, useState } from "react";
import {
  ApiError,
  getJson,
  postJson,
  routes,
  type Inventory,
  type ModelEntry,
  type Stats,
  type TaskView,
} from "@/lib/api";
import type { Host } from "@/lib/machine";
import { loadBody } from "@/lib/model-files";
import { noteSpeed, samples, type Sample } from "@/lib/speed";

/** Poll fast while something is moving, slowly when nothing is. */
const BUSY_POLL_MS = 1000;
const IDLE_POLL_MS = 5000;

const moving = (t: TaskView) => t.status === "queued" || t.status === "running";

/** Notes how fast the served model answered. The log names it as
 * `/v1/models` does, and the inventory by its file. */
async function readSpeeds(inventory: Inventory) {
  const active = inventory.models.find((m) => m.id === inventory.active);
  const [stats, served] = await Promise.all([
    getJson<Stats>(routes.adminStats),
    getJson<{ data?: { id: string }[] }>(routes.models),
  ]);
  const servedId = served.data?.[0]?.id;
  for (const row of stats.recent ?? []) {
    const entry =
      inventory.models.find((m) => m.id === row.model) ??
      (row.model && row.model === servedId ? active : undefined);
    if (!entry || !row.decode_ms || !row.completion_tokens) continue;
    noteSpeed(
      entry.id,
      entry.size_bytes,
      row.completion_tokens,
      (row.completion_tokens * 1000) / row.decode_ms,
    );
  }
}

export function useLibrary() {
  const [inventory, setInventory] = useState<Inventory | null>(null);
  const [tasks, setTasks] = useState<TaskView[]>([]);
  const [host, setHost] = useState<Host | null>(null);
  const [speeds, setSpeeds] = useState<Sample[]>(samples);
  /** The server has no control surface. */
  const [unsupported, setUnsupported] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [loadingId, setLoadingId] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      const [models, taskList] = await Promise.all([
        getJson<Inventory>(routes.adminModels),
        getJson<{ tasks?: TaskView[] }>(routes.adminTasks),
      ]);
      setInventory(models);
      setTasks(taskList.tasks ?? []);
      setUnsupported(false);
    } catch (cause) {
      if (cause instanceof ApiError && cause.isMissingEndpoint) setUnsupported(true);
      else setError(`Could not read the server's models: ${(cause as Error).message}`);
    }
  }, []);

  const busy =
    tasks.some(moving) || (inventory?.models ?? []).some((m) => m.state === "loading");

  useEffect(() => {
    // A poller writes the state it depends on. `busy` and `unsupported`
    // are booleans, so it re-arms at most twice per change of situation.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    void refresh();
    if (unsupported) return;
    const id = setInterval(refresh, busy ? BUSY_POLL_MS : IDLE_POLL_MS);
    return () => clearInterval(id);
  }, [refresh, busy, unsupported]);

  // Asked again after a download, which takes disk. An older server does
  // not know, and then nothing is said about the machine.
  useEffect(() => {
    if (busy) return;
    let live = true;
    getJson<Host>(routes.adminHost).then(
      (answer) => live && setHost(answer),
      () => {},
    );
    return () => {
      live = false;
    };
  }, [busy]);

  const known = inventory !== null;
  const active = inventory?.active;
  useEffect(() => {
    if (!known || !inventory) return;
    let live = true;
    readSpeeds(inventory).then(
      () => live && setSpeeds(samples()),
      () => {},
    );
    return () => {
      live = false;
    };
    // Once per loaded model, not at every poll.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [known, active]);

  /** Whether it was accepted. */
  const act = async (label: string, run: () => Promise<unknown>): Promise<boolean> => {
    let ok = true;
    try {
      await run();
      setError(null);
    } catch (cause) {
      ok = false;
      setError(`${label} failed: ${(cause as Error).message}`);
    }
    await refresh();
    return ok;
  };

  return {
    inventory,
    tasks,
    host,
    speeds,
    unsupported,
    error,
    busy,
    loadingId,
    /** `202` means queued; the entry's state says when it is in. */
    load: async (id: string) => {
      setLoadingId(id);
      await act("Load", () =>
        postJson(routes.adminModelsLoad, loadBody(id, inventory?.models ?? [])),
      );
      setLoadingId(null);
    },
    unload: () => act("Unload", () => postJson(routes.adminModelsUnload)),
    cancel: (taskId: string) => act("Cancel", () => postJson(routes.adminTaskCancel(taskId))),
    /** Any part of a model brings all of it. */
    download: (repo: string, file: string) =>
      act("Download", () => postJson(routes.adminDownload, { repo, file })),
    /** Its files, off the server's disk for good. */
    remove: ({ id, path }: ModelEntry) =>
      act("Delete", () => postJson(routes.adminModelsDelete, { id, path })),
  };
}

export type Library = ReturnType<typeof useLibrary>;
