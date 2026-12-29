import { useEffect, useLayoutEffect, useRef, useState, useSyncExternalStore, type ClipboardEvent } from "react";
import { ComposerPrimitive, useAui, useAuiState } from "@assistant-ui/react";
import {
  ArrowUp,
  CircleAlert,
  ImagePlus,
  Plus,
  Square,
  ListPlus,
} from "lucide-react";
import { Link } from "react-router";
import { Button } from "@/components/ui/button";
import { IMAGE_REQUEST_KEY, pastedName } from "@/lib/attachments";
import type { Command } from "@/lib/commands";
import { onPrefsChange, prefs } from "@/lib/prefs";
import { ToolsMenu } from "@/screens/chat/tools-menu";
import { SlashMenu } from "@/screens/chat/slash-menu";
import { useSlashMenu } from "@/screens/chat/use-slash-menu";
import {
  asksForImage,
  imageCommand,
  IMAGE_QUALITIES,
  imageServer,
  imageServerInfo,
  IMAGE_SIZES,
  IMAGE_STEPS,
  lastImageRequest,
  rememberImageRequest,
  type ImageControl,
  type ImageRequest,
  type ImageSize,
} from "@/lib/image-server";
import { QueuedMessages } from "@/screens/chat/queued-messages";
import { useSendQueue } from "@/screens/chat/use-send-queue";
import { cn } from "@/lib/utils";
import { CameraButton } from "@/screens/chat/camera";
import { ComposerAttachment } from "@/screens/chat/attachments";
import { ACCEPT } from "@/screens/chat/read-file";

/** Files only: photos for a model that sees, text files for any. */
function AddFiles({
  imageRefusal,
  disabled,
  onClosed,
}: {
  imageRefusal: string | null;
  disabled: boolean;
  onClosed: () => void;
}) {
  const aui = useAui();
  const input = useRef<HTMLInputElement>(null);

  const add = async (picked: HTMLInputElement) => {
    const files = [...(picked.files ?? [])];
    // Cleared so that picking the same file again is a change.
    picked.value = "";
    // One at a time, so they line up in the order they were picked. A
    // file that cannot be read has already said why, in the composer.
    for (const file of files) await aui.composer.addAttachment(file).catch(() => {});
    onClosed();
  };

  return (
    <>
      <Button
        type="button"
        variant="ghost"
        size="icon"
        aria-label="Add photos and files"
        title={imageRefusal ? `Add text files. ${imageRefusal}` : "Add photos and files"}
        disabled={disabled}
        onClick={() => input.current?.click()}
      >
        <Plus />
      </Button>
      <input
        ref={input}
        type="file"
        multiple
        hidden
        accept={ACCEPT}
        onChange={(e) => void add(e.currentTarget)}
      />
      {imageRefusal ? null : <CameraButton disabled={disabled} onClosed={onClosed} />}
    </>
  );
}

/** One setting beside the image switch. */
function Choice({
  label,
  value,
  options,
  onChange,
}: {
  label: string;
  value: string;
  options: string[][];
  onChange: (next: string) => void;
}) {
  return (
    <select
      aria-label={label}
      title={label}
      value={value}
      onChange={(e) => onChange(e.target.value)}
      className="mr-1.5 border-l border-line bg-transparent pl-2 text-2xs text-muted outline-none"
    >
      {options.map(([id, text]) => (
        <option key={id} value={id}>
          {text}
        </option>
      ))}
    </select>
  );
}

/**
 * The image switch. Lit, every message goes to the image server with the
 * settings beside it, until it is pressed again.
 */
function ImageSwitch({
  value,
  onToggle,
  onChange,
}: {
  value: ImageRequest | null;
  onToggle: () => void;
  onChange: (next: ImageRequest) => void;
}) {
  const [control, setControl] = useState<ImageControl>("none");
  const on = !!value;
  useEffect(() => {
    if (!on) return;
    let live = true;
    imageServerInfo(imageServer()).then(
      (info) => live && setControl(info.control),
      () => live && setControl("none"),
    );
    return () => {
      live = false;
    };
  }, [on]);
  return (
    <span
      className={cn(
        "inline-flex h-9 items-center rounded-lg border text-xs font-medium transition-colors",
        value
          ? "border-line-strong bg-inset text-fg"
          : "border-transparent text-muted hover:bg-inset hover:text-fg",
      )}
    >
      <button
        type="button"
        aria-pressed={!!value}
        aria-label="Create an image"
        title={value ? "Back to chat" : "Create an image (or type /image)"}
        onClick={onToggle}
        className="flex h-full items-center gap-1.5 rounded-lg px-2.5"
      >
        <ImagePlus className="size-4" aria-hidden />
        Image
      </button>
      {value ? (
        <>
          <Choice
            label="Image size"
            value={value.size}
            options={IMAGE_SIZES.map((size) => [size, size.replace("x", " × ")])}
            onChange={(size) => onChange({ ...value, size: size as ImageSize })}
          />
          {control === "steps" ? (
            <Choice
              label="Image quality, in steps"
              value={String(value.steps ?? "")}
              options={[["", "Auto quality"], ...IMAGE_STEPS.map((n) => [`${n}`, `${n} steps`])]}
              onChange={(n) =>
                onChange({ ...value, steps: IMAGE_STEPS.find((step) => `${step}` === n) })
              }
            />
          ) : control === "quality" ? (
            <Choice
              label="Image quality"
              value={value.quality ?? ""}
              options={[["", "Auto quality"], ...IMAGE_QUALITIES.map((q) => [q, `${q} quality`])]}
              onChange={(q) =>
                onChange({ ...value, quality: IMAGE_QUALITIES.find((name) => name === q) })
              }
            />
          ) : null}
        </>
      ) : null}
    </span>
  );
}

/** Offered when the text reads like a request for a picture. */
function ImageOffer({ ready, onAccept }: { ready: boolean; onAccept: () => void }) {
  return (
    <p className="flex flex-wrap items-center gap-x-2 gap-y-1 px-2 pt-1 text-xs text-muted">
      <ImagePlus className="size-3.5 shrink-0 text-faint" aria-hidden />
      {ready ? (
        <>
          The chat model answers in words.
          <button type="button" className="link" onClick={onAccept}>
            Create an image instead
          </button>
        </>
      ) : (
        <span>
          The chat model answers in words. Creating images needs an image server:{" "}
          <Link to="/ui/connect" className="link">
            set one up
          </Link>
          .
        </span>
      )}
    </p>
  );
}

export type ComposerProps = {
  /** Why a message to the model cannot be sent now, or null. */
  disabledReason: string | null;
  /** Why the served model cannot be shown an image, or null. */
  imageRefusal: string | null;
  imageServerSet: boolean;
  /** Why the last file was not added. */
  error: string | null;
  /** The chat that messages wait in. `null` is a new one. */
  conversationId: string | null;
  imageMode: ImageRequest | null;
  onImageMode: (next: ImageRequest | null) => void;
  /** A `/` command other than `/image`, which is the composer's own. */
  onCommand: (name: Exclude<Command["name"], "image">) => void;
  /** An answer has ended. `true` when that started another run. */
  onAnswer: () => boolean;
};

export function Composer({
  disabledReason,
  imageRefusal,
  imageServerSet,
  error,
  conversationId,
  imageMode,
  onImageMode,
  onCommand,
  onAnswer,
}: ComposerProps) {
  const aui = useAui();
  const isRunning = useAuiState((s) => s.thread.isRunning);
  const isEmpty = useAuiState((s) => s.composer.isEmpty);
  const hasFiles = useAuiState((s) => s.composer.attachments.length > 0);
  const text = useAuiState((s) => s.composer.text);
  const { sendOnEnter } = useSyncExternalStore(onPrefsChange, prefs);
  // Pressed with no image server set: the line above the box says so.
  const [asked, setAsked] = useState(false);
  const wantsImage = asked || asksForImage(text);
  const form = useRef<HTMLFormElement>(null);
  const focusInput = () => form.current?.querySelector("textarea")?.focus();
  const startImage = () => {
    if (imageServerSet) onImageMode(lastImageRequest());
    else setAsked(true);
    focusInput();
  };

  /** A long text goes beside the message, where it can be read and removed. */
  const pasteAsFile = (event: ClipboardEvent<HTMLTextAreaElement>) => {
    const pasted = event.clipboardData.getData("text/plain");
    const limit = prefs().pasteAsFileChars;
    const isText = !event.clipboardData.files.length;
    if (imageMode || !isText || !limit || pasted.length <= limit) return;
    event.preventDefault();
    const taken = aui.composer.getState().attachments.map((file) => file.name);
    const file = new File([pasted], pastedName(taken), { type: "text/plain" });
    // Too long for a file as well: the composer has said so.
    aui.composer.addAttachment(file).catch(() => {});
  };

  // Typing anywhere on the page writes here.
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key.length !== 1 || event.key === " " || event.isComposing) return;
      if (event.metaKey || event.ctrlKey || event.altKey || event.defaultPrevented) return;
      if (document.activeElement !== document.body) return;
      form.current?.querySelector("textarea")?.focus();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const menu = useSlashMenu(text, (name) => {
    aui.composer.setText("");
    if (name === "image") startImage();
    else onCommand(name);
  });

  // `/image a tree` is the switch and the prompt in one line.
  const command = imageServerSet ? imageCommand(text) : null;
  useLayoutEffect(() => {
    if (command === null) return;
    aui.composer.setText(command);
    if (!imageMode) onImageMode(lastImageRequest());
  }, [command, aui, imageMode, onImageMode]);

  // The image server answers whether or not a model is loaded here.
  const blocked = imageMode ? null : disabledReason;
  const waiting = useSendQueue(conversationId, !!blocked, onAnswer);

  /** Enter while an answer is being written. */
  const enqueue = () => {
    const { text: typed, attachments } = aui.composer.getState();
    const text = typed.trim();
    const files = imageMode ? [] : attachments;
    if (!text && !files.length) return;
    waiting.add(text, {
      role: "user",
      content: text ? [{ type: "text", text }] : [],
      attachments: files.map(({ file: _file, ...one }) => ({
        ...one,
        content: one.content ?? [],
        status: { type: "complete" as const },
      })),
      ...(imageMode ? { metadata: { custom: { [IMAGE_REQUEST_KEY]: imageMode } } } : {}),
    });
    aui.composer.setText("");
    if (files.length) aui.composer.clearAttachments();
  };

  return (
    <ComposerPrimitive.Root
      ref={form}
      onSubmit={(event) => {
        // Read again here: Enter can arrive before the switch above has.
        if (aui.thread.getState().isRunning) {
          event.preventDefault();
          enqueue();
          return;
        }
        const typed = aui.composer.getState().text;
        const prompt = imageServerSet ? imageCommand(typed) : null;
        const request = imageMode ?? (prompt === null ? null : lastImageRequest());
        if (!request) return;
        // An image request is marked on the message itself, so an edit, a
        // retry and a reloaded chat all know where it was sent.
        event.preventDefault();
        const text = (prompt ?? typed).trim();
        if (!text) return;
        onImageMode(request);
        aui.composer.setText("");
        aui.thread.append({
          role: "user",
          content: [{ type: "text", text }],
          metadata: { custom: { [IMAGE_REQUEST_KEY]: request } },
        });
      }}
      className={cn(
        "flex w-full flex-col rounded-2xl border border-line bg-raised p-2 transition-colors focus-within:border-line-strong",
        blocked && "opacity-70",
      )}
    >
      {hasFiles && !imageMode ? (
        <div className="flex flex-wrap gap-2.5 px-1.5 pt-1.5 pb-1">
          <ComposerPrimitive.Attachments components={{ Attachment: ComposerAttachment }} />
        </div>
      ) : null}
      {error ? (
        <p role="alert" className="flex items-start gap-1.5 px-2 pt-1 text-xs text-err">
          <CircleAlert className="mt-px size-3.5 shrink-0" aria-hidden />
          {error}
        </p>
      ) : null}
      {wantsImage && !imageMode ? (
        <ImageOffer ready={imageServerSet} onAccept={startImage} />
      ) : null}
      <QueuedMessages
        {...waiting}
        blocked={!!blocked || isRunning}
        onSend={waiting.release}
        onEdit={(item) => {
          waiting.remove(item.id);
          aui.composer.setText([item.text, text].filter(Boolean).join("\n"));
          focusInput();
        }}
        onRemove={waiting.remove}
      />
      <SlashMenu {...menu} />
      <ComposerPrimitive.Input
        rows={1}
        autoFocus
        disabled={!!blocked}
        dir="auto"
        submitMode={sendOnEnter ? "enter" : "ctrlEnter"}
        onPaste={pasteAsFile}
        onKeyDown={(event) => {
          menu.onKeyDown(event);
          // The box itself sends nothing while an answer is being written.
          if (!isRunning || event.defaultPrevented || event.nativeEvent.isComposing) return;
          const sends = event.key === "Enter" && !event.shiftKey && (sendOnEnter || event.ctrlKey || event.metaKey);
          if (!sends) return;
          event.preventDefault();
          enqueue();
        }}
        placeholder={blocked ?? (imageMode ? "Describe the image" : "Ask anything")}
        className="max-h-56 min-h-9 w-full resize-none bg-transparent px-2 py-1.5 text-base outline-none placeholder:text-faint disabled:cursor-not-allowed"
      />
      <div className="flex items-center gap-1.5">
        <AddFiles
          imageRefusal={imageRefusal}
          disabled={!!disabledReason || !!imageMode}
          onClosed={focusInput}
        />
        <ImageSwitch
          value={imageMode}
          onToggle={() => {
            if (!imageMode) return startImage();
            onImageMode(null);
            focusInput();
          }}
          onChange={(next) => {
            rememberImageRequest(next);
            onImageMode(next);
          }}
        />
        {imageMode ? null : <ToolsMenu />}
        <span className="flex-1" />
        {isRunning && !isEmpty ? (
          <Button type="submit" variant="primary" size="round" aria-label="Send after this answer" title="Send after this answer">
            <ListPlus />
          </Button>
        ) : null}
        {isRunning ? (
          // Stop is both tiers: assistant-ui aborts the fetch, and the
          // adapter POSTs /v1/cancel with the request_id the server named
          // on the first chunk. It cancels on the server, not just here.
          <ComposerPrimitive.Cancel asChild>
            <Button variant="default" size="round" aria-label="Stop generating">
              {/* A square is optically larger than a circle of the same
                  box, so the stop glyph is drawn smaller than the arrow
                  rather than at the size class's default. */}
              <Square className="size-3 fill-current" />
            </Button>
          </ComposerPrimitive.Cancel>
        ) : (
          <Button
            type="submit"
            variant="primary"
            size="round"
            aria-label="Send"
            disabled={!!blocked || isEmpty}
          >
            {/* The head of an up arrow holds more ink than its shaft, so
                the perceived centre sits high; half a pixel brings it
                back. */}
            <ArrowUp className="translate-y-[0.5px]" />
          </Button>
        )}
      </div>
    </ComposerPrimitive.Root>
  );
}
