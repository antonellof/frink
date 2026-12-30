// The server's models, and loading another one: shared by the menu in the
// header and by "Regenerate with".

import { createContext, useCallback, useContext, useEffect, useRef, useState } from "react";
import { ApiError, getJson, postJson, routes, type Inventory } from "@/lib/api";
import { loadBody } from "@/lib/model-files";
import { marks, setMarks, used } from "@/lib/model-marks";

/** How often the inventory is read again while a load is in flight. */
const LOAD_POLL_MS = 1000;

/**
 * A swap is a real server-side action (`POST /admin/models/load`), not a
 * per-request parameter: this server serves one checkpoint at a time.
 *
 * The POST answers `202 Accepted` the moment the load task is QUEUED, not
 * when the weights are in. So `GET /admin/models` is polled, whose entry
 * for the target reads `loading` while the worker runs and then `loaded`
 * or `error`.
 */
export function useModels(onSwitched: () => Promise<void>) {
  const [inventory, setInventory] = useState<Inventory | null>(null);
  const [unsupported, setUnsupported] = useState(false);
  /** The id a load was accepted for, until the server reports a verdict. */
  const [loading, setLoading] = useState<string | null>(null);
  /** The id a load is being asked for: the server may take its time to accept. */
  const [asking, setAsking] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const waiting = useRef<((loaded: boolean) => void) | null>(null);

  const refresh = useCallback(() => {
    return getJson<Inventory>(routes.adminModels)
      .then((inv) => {
        setInventory(inv);
        return inv;
      })
      .catch((e) => {
        if (e instanceof ApiError && e.isMissingEndpoint) setUnsupported(true);
        return null;
      });
  }, []);

  // The inventory is the source of truth for the outcome: `loading` ->
  // keep waiting, `loaded` -> done, `error` -> the message the server kept
  // for it. Anything else (the entry gone, another client unloaded it)
  // ends the wait without a claim.
  useEffect(() => {
    if (!loading) return;
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout>;
    const tick = async () => {
      const inv = await refresh();
      if (cancelled) return;
      const entry = inv?.models.find((m) => m.id === loading);
      if (!inv || entry?.state === "loading") {
        timer = setTimeout(tick, LOAD_POLL_MS);
        return;
      }
      const loaded = entry?.state === "loaded" || inv.active === loading;
      if (loaded) {
        setMarks(used(marks(), loading));
        await onSwitched();
      } else
        setError(
          entry?.state === "error"
            ? (entry.error ?? `Loading ${loading} failed.`)
            : `Loading ${loading} ended without a verdict from the server.`,
        );
      if (cancelled) return;
      setLoading(null);
      waiting.current?.(loaded);
      waiting.current = null;
    };
    void tick();
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [loading, refresh, onSwitched]);

  /** Load `id`. The promise tells whether the model is in and is the one
   * answering. */
  const swap = useCallback(
    async (id: string): Promise<boolean> => {
      setError(null);
      setAsking(id);
      try {
        await postJson(routes.adminModelsLoad, loadBody(id, inventory?.models ?? []));
      } catch (e) {
        setError((e as Error).message);
        return false;
      } finally {
        setAsking(null);
      }
      setLoading(id);
      return new Promise((resolve) => {
        waiting.current?.(false);
        waiting.current = resolve;
      });
    },
    [inventory],
  );

  return { inventory, unsupported, loading: loading ?? asking, error, refresh, swap };
}

export type Models = ReturnType<typeof useModels>;

export const ModelsContext = createContext<Models | null>(null);

export function useModelsContext(): Models {
  const models = useContext(ModelsContext);
  if (!models) throw new Error("ModelsContext is missing");
  return models;
}
