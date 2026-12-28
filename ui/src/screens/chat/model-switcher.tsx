import { useCallback, useEffect, useState } from "react";
import * as Popover from "@radix-ui/react-popover";
import { Link } from "react-router";
import {
  Check,
  ChevronDown,
  Image as ImageIcon,
  ImagePlus,
  Loader2,
  Search,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { ApiError, getJson, postJson, routes, type Inventory } from "@/lib/api";
import { fmtBytes } from "@/lib/format";
import { imageServerInfo, type ImageServer } from "@/lib/image-server";
import { fileKindOf, loadBody, projectorFor } from "@/lib/model-files";
import { cn } from "@/lib/utils";

/** How often the switcher re-reads the inventory while a load is in flight. */
const LOAD_POLL_MS = 1000;

/**
 * Switch the served model without leaving the conversation.
 *
 * A swap is a real server-side action (`POST /admin/models/load`), not a
 * per-request parameter — this server serves one checkpoint at a time.
 * The menu says so rather than implying the next message could pick a
 * different model on its own.
 *
 * The POST answers `202 Accepted` the moment the load task is QUEUED,
 * not when the weights are in: a checkpoint takes seconds to minutes to
 * mmap and probe. So the request's return is not the swap's end. The
 * switcher polls `GET /admin/models`, whose entry for the target reads
 * `loading` while the worker runs and then `loaded` or `error`, and the
 * header shows a spinner with the target's name for the whole of that
 * window — including after the menu is closed, which is where the old
 * version went silent and the header kept naming the previous model.
 */
export function ModelSwitcher({
  active,
  onSwitched,
  onLoadingChange,
  images,
  imageOn,
  onImage,
}: {
  active: string | null;
  onSwitched: () => void;
  /** The id a load is in flight for, or `null` once it has a verdict. */
  onLoadingChange: (id: string | null) => void;
  /** The image server, whose model is listed apart: it answers beside the
   * loaded one and is not loaded by this menu. */
  images: ImageServer;
  imageOn: boolean;
  onImage: (on: boolean) => void;
}) {
  const [inventory, setInventory] = useState<Inventory | null>(null);
  const [unsupported, setUnsupported] = useState(false);
  /** The id a load was accepted for, until the server reports a verdict. */
  const [loading, setLoading] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  // Controlled, so that picking an entry closes the menu: the header
  // trigger carries the spinner from there on, and an error re-opens
  // nothing -- it is shown the next time the menu is opened.
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  // The parent disables the composer for the same window; one state,
  // reported outward, so the two cannot disagree about when it ends.
  useEffect(() => onLoadingChange(loading), [loading, onLoadingChange]);
  // `null` while it is asked, `false` when nothing answered.
  const [imageModel, setImageModel] = useState<string | false | null>(null);
  useEffect(() => {
    if (!images.base || !(open || imageOn)) return;
    let live = true;
    imageServerInfo(images).then(
      (info) => live && setImageModel(info.model),
      () => live && setImageModel(false),
    );
    return () => {
      live = false;
    };
  }, [images, open, imageOn]);
  const needle = query.trim().toLowerCase();
  const files = inventory?.models ?? [];
  const models = files.filter((m) => fileKindOf(m) === "model");
  const visible = models.filter(
    (m) =>
      !needle ||
      m.id.toLowerCase().includes(needle) ||
      (m.quant ?? "").toLowerCase().includes(needle) ||
      (m.arch ?? "").toLowerCase().includes(needle),
  );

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

  // While a load is in flight, the inventory is the source of truth for
  // its outcome: `loading` -> keep waiting, `loaded` -> done, `error` ->
  // the message the server kept for it. Anything else (the entry gone,
  // another client unloaded it) ends the wait without a claim.
  useEffect(() => {
    if (!loading) return;
    let cancelled = false;
    const tick = async () => {
      const inv = await refresh();
      if (cancelled || !inv) return;
      const entry = inv.models.find((m) => m.id === loading);
      if (entry?.state === "loading") return;
      if (entry?.state === "loaded" || inv.active === loading) {
        onSwitched();
      } else if (entry?.state === "error") {
        setError(entry.error ?? `Loading ${loading} failed.`);
      } else {
        setError(`Loading ${loading} ended without a verdict from the server.`);
      }
      setLoading(null);
    };
    void tick();
    const id = setInterval(tick, LOAD_POLL_MS);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, [loading, refresh, onSwitched]);

  const pick = (id: string) => {
    onImage(false);
    if (id === inventory?.active) setOpen(false);
    else void swap(id);
  };

  const swap = async (id: string) => {
    setError(null);
    try {
      await postJson(routes.adminModelsLoad, loadBody(id, files));
      setLoading(id);
      setOpen(false);
    } catch (e) {
      setError((e as Error).message);
    }
  };

  return (
    <Popover.Root
      open={open}
      onOpenChange={(next) => {
        setOpen(next);
        if (next) void refresh();
      }}
    >
      <Popover.Trigger asChild>
        <Button
          variant="default"
          size="sm"
          className="max-w-[16rem]"
          aria-busy={!!loading}
        >
          {loading ? (
            <Loader2 className="size-3.5 shrink-0 animate-spin" />
          ) : imageOn ? (
            <ImagePlus className="size-3.5 shrink-0" aria-label="Creating images with" />
          ) : null}
          <span className="truncate font-mono text-2xs">
            {loading ?? ((imageOn && imageModel) || active || "no model loaded")}
          </span>
          <ChevronDown className="text-faint" />
        </Button>
      </Popover.Trigger>
      <Popover.Portal>
        <Popover.Content
          align="end"
          sideOffset={6}
          collisionPadding={12}
          className="z-50 w-[min(24rem,calc(100vw-1.5rem))] rounded-xl border border-line bg-raised p-1.5 shadow-pop data-[state=open]:animate-in data-[state=open]:fade-in-0 data-[state=open]:zoom-in-95"
        >
          {unsupported ? (
            <p className="p-2 text-xs text-faint">
              This build has no <code className="font-mono">/admin</code>{" "}
              control surface, so the model cannot be swapped from here.
            </p>
          ) : !inventory ? (
            <p className="p-2 text-xs text-faint">Reading the inventory…</p>
          ) : !models.length ? (
            <p className="p-2 text-xs text-faint">
              No checkpoints found.{" "}
              <Link to="/ui/models" className="link">
                Download one
              </Link>
              .
            </p>
          ) : (
            <>
              <div className="relative mb-1">
                <Search className="pointer-events-none absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-faint" />
                <input
                  autoFocus
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  placeholder="Search models"
                  aria-label="Search models"
                  className="h-8 w-full rounded-lg border border-line bg-inset pr-2 pl-8 text-xs text-fg placeholder:text-faint focus:border-fg/30 focus:outline-none"
                />
              </div>
              {!visible.length ? (
                <p className="p-2 text-xs text-faint">Nothing matches “{query}”.</p>
              ) : null}
              <ul className="max-h-72 space-y-0.5 overflow-y-auto">
              {visible.map((entry) => {
                const isActive = entry.id === inventory.active && !imageOn;
                // The server's own view, so a load started by another
                // client shows here too, not only one this menu began.
                const isLoading =
                  entry.id === loading || entry.state === "loading";
                return (
                  <li key={entry.id}>
                    <button
                      type="button"
                      disabled={isActive || !!loading || isLoading}
                      onClick={() => pick(entry.id)}
                      className={cn(
                        "flex w-full items-center gap-2 rounded-lg px-2 py-1.5 text-left transition-colors",
                        isActive
                          ? "bg-inset font-medium text-fg"
                          : "hover:bg-inset disabled:opacity-50",
                      )}
                    >
                      {isLoading ? (
                        <Loader2 className="size-3.5 shrink-0 animate-spin" />
                      ) : isActive ? (
                        <Check className="size-3.5 shrink-0" />
                      ) : (
                        <span className="size-3.5 shrink-0" />
                      )}
                      <span className="min-w-0 flex-1">
                        <span className="block truncate font-mono text-xs">
                          {entry.id}
                        </span>
                        <span className="block truncate text-2xs text-faint">
                          {isLoading
                            ? "loading…"
                            : [entry.quant, entry.arch, fmtBytes(entry.size_bytes)]
                                .filter(Boolean)
                                .join(" · ")}
                        </span>
                      </span>
                      {projectorFor(entry, files) ? (
                        <span className="flex shrink-0 items-center gap-1 text-2xs text-faint">
                          <ImageIcon className="size-3" aria-hidden />
                          reads images
                        </span>
                      ) : null}
                    </button>
                  </li>
                );
              })}
            </ul>
            </>
          )}
          <div className="mt-1 border-t border-line pt-1">
            <p className="px-2 py-1 text-2xs text-faint">Creates images</p>
            {!images.base ? (
              <p className="px-2 pb-1.5 text-xs text-faint">
                No image server is set.{" "}
                <Link to="/ui/connect" className="link">
                  Set one up
                </Link>
                .
              </p>
            ) : (
              <button
                type="button"
                disabled={!imageModel}
                aria-pressed={imageOn}
                onClick={() => {
                  onImage(true);
                  setOpen(false);
                }}
                className={cn(
                  "flex w-full items-center gap-2 rounded-lg px-2 py-1.5 text-left transition-colors",
                  imageOn ? "bg-inset font-medium text-fg" : "hover:bg-inset disabled:opacity-50",
                )}
              >
                {imageOn ? (
                  <Check className="size-3.5 shrink-0" />
                ) : (
                  <ImagePlus className="size-3.5 shrink-0 text-faint" />
                )}
                <span className="min-w-0 flex-1">
                  <span className="block truncate font-mono text-xs">
                    {imageModel || new URL(images.base).host}
                  </span>
                  <span className="block truncate text-2xs text-faint">
                    {imageModel === false
                      ? "the image server does not answer"
                      : `image server at ${new URL(images.base).host}`}
                  </span>
                </span>
              </button>
            )}
          </div>
          {error ? (
            <p className="mt-1 rounded-lg bg-err-soft px-2 py-1.5 text-2xs text-err">
              {error}
            </p>
          ) : null}
          <p className="mt-1 border-t border-line px-2 pt-1.5 text-2xs text-faint">
            Loading a checkpoint swaps it for every client of this server. A
            request already in flight finishes on the weights it started on.
          </p>
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
  );
}
