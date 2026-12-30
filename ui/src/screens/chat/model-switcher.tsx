import { useEffect, useState, useSyncExternalStore, type KeyboardEvent } from "react";
import * as Dialog from "@radix-ui/react-dialog";
import { Link } from "react-router";
import {
  Box,
  Check,
  Image as ImageIcon,
  ImagePlus,
  Loader2,
  Search,
  X,
} from "lucide-react";
import { ModelIcon } from "@/components/model-icon";
import { ModelLabel } from "@/components/model-label";
import { Button } from "@/components/ui/button";
import { fmtBytes, fmtDuration } from "@/lib/format";
import { imageServerInfo, type ImageServer } from "@/lib/image-server";
import { canChat, projectorFor } from "@/lib/model-files";
import { marks, menuSections, onMarksChange } from "@/lib/model-marks";
import { useSeconds } from "@/lib/use-seconds";
import { cn } from "@/lib/utils";
import { useModelsContext } from "@/screens/chat/use-models";

const ROW =
  "flex w-full items-center gap-3 rounded-lg px-3 py-2.5 text-left hover:bg-inset focus-visible:bg-inset disabled:pointer-events-none disabled:opacity-50";
const HEADING = "px-3 pt-3 pb-1 text-xs text-faint";
const NOTE = "px-3 py-2 text-sm text-muted";

/** The arrows go through the rows, and Enter in the search box takes the first. */
function moveBetweenRows(event: KeyboardEvent<HTMLElement>) {
  const step = { ArrowDown: 1, ArrowUp: -1 }[event.key];
  const searched = event.target instanceof HTMLInputElement && event.target.value.trim();
  if (!step && !(event.key === "Enter" && searched)) return;
  if (event.nativeEvent.isComposing) return;
  const rows = [...event.currentTarget.querySelectorAll<HTMLButtonElement>("[data-row]:enabled")];
  event.preventDefault();
  if (!step) return rows[0]?.click();
  const at = rows.findIndex((row) => row === document.activeElement);
  rows.at(at < 0 && step < 0 ? -1 : (at + step) % rows.length)?.focus();
}

/** What a load says while it runs, since a large file takes a while. */
function LoadingNote() {
  const seconds = useSeconds();
  return <>Loading… {seconds ? fmtDuration(seconds) : null}</>;
}

/**
 * Switch the served model without leaving the conversation.
 *
 * A window, not a menu on the button: the button is in the middle of a new
 * chat, and the list is taller than the room above it. It says that a swap
 * is for everyone the server answers. The button shows a spinner with the
 * target's name until the server has a verdict, and so does the row in the
 * window, which stays open until the model is in (`use-models.ts`).
 */
export function ModelSwitcher({
  active,
  open,
  onOpenChange: setOpen,
  images,
  imageOn,
  onImage,
}: {
  active: string | null;
  open: boolean;
  onOpenChange: (open: boolean) => void;
  /** The image server, whose model is listed apart: it answers beside the
   * loaded one and is not loaded from here. */
  images: ImageServer;
  imageOn: boolean;
  onImage: (on: boolean) => void;
}) {
  const { inventory, unsupported, loading, error, refresh, swap } = useModelsContext();
  const [query, setQuery] = useState("");
  useEffect(() => {
    if (open) void refresh();
  }, [open, refresh]);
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
  const kept = useSyncExternalStore(onMarksChange, marks);
  const files = inventory?.models ?? [];
  const models = files.filter(canChat);
  const sections = menuSections(models, kept, inventory?.active, query);

  const pick = (id: string) => {
    onImage(false);
    if (id === inventory?.active) setOpen(false);
    else void swap(id).then((loaded) => loaded && setOpen(false));
  };

  return (
    <Dialog.Root open={open} onOpenChange={setOpen}>
      <Dialog.Trigger asChild>
        <button
          type="button"
          aria-label={`Model: ${loading ?? active ?? "none"}`}
          aria-busy={!!loading}
          className="flex h-6 max-w-48 min-w-0 items-center gap-1.5 rounded-md bg-inset px-1.5 text-xs hover:bg-line-strong/60"
        >
          {loading ? (
            <Loader2 className="size-3.5 shrink-0 animate-spin" />
          ) : imageOn ? (
            <ImagePlus className="size-3.5 shrink-0" aria-label="Creating images with" />
          ) : (
            <ModelIcon model={active ?? ""} className="size-3.5 rounded-sm">
              <Box className="size-3.5 shrink-0" aria-hidden />
            </ModelIcon>
          )}
          <ModelLabel short id={loading ?? ((imageOn ? imageModel || "Image server" : active) || "No model")} />
        </button>
      </Dialog.Trigger>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-50 bg-black/40 backdrop-blur-xs data-[state=open]:animate-in data-[state=open]:fade-in-0" />
        <Dialog.Content
          aria-describedby={undefined}
          onKeyDown={moveBetweenRows}
          onCloseAutoFocus={(event) => {
            setQuery("");
            // The next thing is to write, not to change the model again.
            event.preventDefault();
            document.querySelector<HTMLElement>("main textarea")?.focus();
          }}
          className="fixed top-1/2 left-1/2 z-50 flex max-h-[min(40rem,calc(100dvh-2rem))] w-[calc(100vw-2rem)] max-w-lg -translate-x-1/2 -translate-y-1/2 flex-col overflow-hidden rounded-2xl border border-line bg-bg shadow-pop outline-none data-[state=open]:animate-in data-[state=open]:fade-in-0"
        >
          <div className="flex shrink-0 items-center px-5 pt-4 pb-3">
            <Dialog.Title className="flex-1 text-lg font-semibold">Choose a model</Dialog.Title>
            <Dialog.Close asChild>
              <Button variant="ghost" size="iconSm" aria-label="Close">
                <X />
              </Button>
            </Dialog.Close>
          </div>
          {models.length ? (
            <div className="relative shrink-0 px-5 pb-2">
              <Search className="pointer-events-none absolute top-3 left-8 size-4 text-faint" />
              <input
                autoFocus
                type="search"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Search models"
                aria-label="Search models"
                className="h-10 w-full rounded-lg border border-line bg-raised pr-3 pl-10 text-sm placeholder:text-faint focus:border-line-strong focus:outline-none"
              />
            </div>
          ) : null}

          <div className="min-h-0 flex-1 overflow-y-auto px-3 pt-1 pb-3">
            {unsupported ? (
              <p className={NOTE}>
                This server has no <code className="font-mono">/admin</code> routes, so its model
                cannot be changed from here.
              </p>
            ) : !inventory ? (
              <p className={NOTE}>Reading the list…</p>
            ) : !models.length ? (
              <p className={NOTE}>
                No models found.{" "}
                <Link to="/ui/models" className="link">
                  Download one
                </Link>
                .
              </p>
            ) : !sections.length ? (
              <p className={NOTE}>
                {query.trim() ? `Nothing matches “${query}”.` : "Every model is hidden."}
              </p>
            ) : (
              sections.map(({ label, models: listed }) => (
                <div key={label}>
                  {label ? <p className={HEADING}>{label}</p> : null}
                  <ul className="space-y-0.5">
                    {listed.map((entry) => {
                      const isActive = entry.id === inventory.active && !imageOn;
                      // The server's own view, so a load started by another
                      // client shows here too, not only one begun here.
                      const isLoading = entry.id === loading || entry.state === "loading";
                      return (
                        <li key={entry.id}>
                          <button
                            type="button"
                            data-row
                            aria-current={isActive || undefined}
                            disabled={!!loading || isLoading}
                            onClick={() => pick(entry.id)}
                            className={cn(ROW, isActive && !loading && "bg-inset", isLoading && "bg-inset disabled:opacity-100")}
                          >
                            {isLoading ? (
                              <Loader2 className="size-4 shrink-0 animate-spin" />
                            ) : (
                              <Check className={cn("size-4 shrink-0", !isActive && "invisible")} />
                            )}
                            <ModelIcon model={entry.id} className="size-6 rounded-md border border-line">
                              <Box className="size-6 shrink-0 p-1 text-faint" aria-hidden />
                            </ModelIcon>
                            <span className="min-w-0 flex-1">
                              <ModelLabel id={entry.id} className="text-sm" />
                              <span className="mt-0.5 block truncate text-xs text-faint">
                                {isLoading ? (
                                  <>
                                    <LoadingNote /> · {fmtBytes(entry.size_bytes)}
                                  </>
                                ) : (
                                  [entry.quant, entry.arch, fmtBytes(entry.size_bytes)].filter(Boolean).join(" · ")
                                )}
                              </span>
                            </span>
                            {projectorFor(entry, files) ? (
                              <span className="flex shrink-0 items-center gap-1 text-xs text-faint">
                                <ImageIcon className="size-3.5" aria-hidden />
                                reads images
                              </span>
                            ) : null}
                          </button>
                        </li>
                      );
                    })}
                  </ul>
                </div>
              ))
            )}

            <p className={HEADING}>Creates images</p>
            {!images.base ? (
              <p className={NOTE}>
                No image server is set.{" "}
                <Link to="/ui/connect" className="link">
                  Set one up
                </Link>
                .
              </p>
            ) : (
              <button
                type="button"
                data-row
                disabled={!imageModel}
                aria-pressed={imageOn}
                onClick={() => {
                  onImage(true);
                  setOpen(false);
                }}
                className={cn(ROW, imageOn && "bg-inset")}
              >
                {imageOn ? (
                  <Check className="size-4 shrink-0" />
                ) : (
                  <ImagePlus className="size-4 shrink-0 text-faint" />
                )}
                <span className="min-w-0 flex-1">
                  <span className="block truncate text-sm font-medium">
                    {imageModel || "Image server"}
                  </span>
                  <span className="mt-0.5 block truncate text-xs text-faint">
                    {new URL(images.base).host}
                    {imageModel === false ? " does not answer" : null}
                  </span>
                </span>
              </button>
            )}
          </div>

          <div className="shrink-0 border-t border-line px-5 py-3 text-xs text-faint">
            {error ? <p className="mb-2 rounded-lg bg-err-soft px-2.5 py-2 text-err">{error}</p> : null}
            Changing the model changes it for everyone this server answers.
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
