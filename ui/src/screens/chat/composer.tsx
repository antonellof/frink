import { useEffect, useLayoutEffect, useRef, useState, useSyncExternalStore, type ClipboardEvent, type ReactNode } from "react";
import { ComposerPrimitive, useAui, useAuiState } from "@assistant-ui/react";
import {
  ArrowUp,
  CircleAlert,
  ImagePlus,
  Loader2,
  Square,
  ListPlus,
} from "lucide-react";
import { Link } from "react-router";
import { Button } from "@/components/ui/button";
import { Select } from "@/components/ui/select";
import { IMAGE_REQUEST_KEY, pastedName } from "@/lib/attachments";
import { COMMANDS, commandsFor, type Command } from "@/lib/commands";
import { mcp, offers, onMcpChange } from "@/lib/mcp-servers";
import { plainName } from "@/lib/mcp-files";
import { found, mentionAt, withMention } from "@/lib/mention";
import { onPrefsChange, prefs } from "@/lib/prefs";
import { AddMenu } from "@/screens/chat/add-menu";
import { McpForm } from "@/screens/chat/mcp-form";
import { Picker } from "@/screens/chat/picker";
import { useMcpPick } from "@/screens/chat/use-mcp-pick";
import { usePicker } from "@/screens/chat/use-picker";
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
import { ComposerAttachment } from "@/screens/chat/attachments";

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
    <Select
      small
      aria-label={label}
      title={label}
      value={value}
      onChange={(e) => onChange(e.target.value)}
      className="mr-1.5 border-l border-line pl-2"
    >
      {options.map(([id, text]) => (
        <option key={id} value={id}>
          {text}
        </option>
      ))}
    </Select>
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
        "inline-flex h-7 items-center rounded-lg border text-xs font-medium transition-colors",
        value
          ? "border-line-strong bg-inset text-fg"
          : "border-transparent hover:bg-inset",
      )}
    >
      <button
        type="button"
        aria-pressed={!!value}
        aria-label="Create an image"
        title={value ? "Back to chat" : "Create an image (or type /image)"}
        onClick={onToggle}
        className="flex h-full items-center gap-1.5 rounded-lg px-1.5"
      >
        <ImagePlus className="size-4" aria-hidden />
        {value ? "Image" : null}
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

/** Taller than the box with one line in it, in pixels. */
const ONE_LINE = 44;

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
  /** The context, the model and how it thinks. */
  controls: ReactNode;
  samplingChanged: boolean;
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
  controls,
  samplingChanged,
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

  // One row on a wide screen, while the text fits in it. It goes back to one
  // when the box is emptied, not when a line is: the words must not jump
  // while typing.
  const [wrapped, setWrapped] = useState(false);
  if (wrapped && !text) setWrapped(false);
  const tall = wrapped || !!imageMode;

  const servers = useSyncExternalStore(onMcpChange, mcp);
  const mcpPick = useMcpPick(conversationId);

  // A `/`: Studio's commands, then the prompts of the servers.
  const commands = [
    ...COMMANDS.map(({ name, what }) => ({
      name: name as string,
      what: what as string,
      from: undefined as string | undefined,
      run: () => (name === "image" ? startImage() : onCommand(name)),
    })),
    ...offers(servers, "prompts").flatMap((offer) =>
      offer.listed.items.map((prompt) => ({
        name: plainName(prompt.name).replaceAll(" ", "-"),
        what: prompt.description ?? prompt.title ?? "",
        from: offer.server.name,
        run: () => mcpPick.prompt(offer, prompt),
      })),
    ),
  ];
  const slash = usePicker(
    text,
    commandsFor(text, commands).map((one, i) => ({ ...one, id: `${i}`, label: `/${one.name}` })),
    ({ run }) => {
      aui.composer.setText("");
      run();
    },
  );

  // An `@`: what the servers can be asked to read.
  const [caret, setCaret] = useState(0);
  const mention = imageMode ? null : mentionAt(text, caret);
  const readable = offers(servers, "resources").flatMap((offer) =>
    offer.listed.items.map((resource) => ({
      offer,
      resource,
      name: plainName(resource.title ?? resource.name),
      also: `${resource.name} ${resource.uri} ${offer.server.name}`,
    })),
  );
  const at = usePicker(
    mention ? `${mention.start}@${mention.query}` : "",
    (mention ? found(readable, mention.query) : []).map((one, i) => ({
      ...one,
      id: `${i}`,
      label: one.name,
      what: one.resource.description ?? one.resource.uri,
      from: one.offer.server.name,
    })),
    ({ offer, resource, name }) =>
      mcpPick.resource(offer, resource, () => {
        if (!mention) return;
        const next = withMention(text, mention, name);
        aui.composer.setText(next.text);
        setCaret(next.caret);
        requestAnimationFrame(() => {
          focusInput();
          form.current?.querySelector("textarea")?.setSelectionRange(next.caret, next.caret);
        });
      }),
  );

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
        "flex w-full flex-col rounded-3xl border border-line bg-box px-2.5 py-2 shadow-pop focus-within:border-line-strong",
        blocked && "opacity-70",
      )}
    >
      {hasFiles && !imageMode ? (
        <div className="flex flex-wrap gap-2.5 px-1.5 pt-1.5 pb-1">
          <ComposerPrimitive.Attachments components={{ Attachment: ComposerAttachment }} />
        </div>
      ) : null}
      {[error, mcpPick.error].map((why, i) =>
        why ? (
          <p key={i} role="alert" className="flex items-start gap-1.5 px-2 pt-1 text-xs text-err">
            <CircleAlert className="mt-px size-3.5 shrink-0" aria-hidden />
            <span className="min-w-0 break-words">{why}</span>
          </p>
        ) : null,
      )}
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
      {mcpPick.asked ? <McpForm asked={mcpPick.asked} onClose={mcpPick.closeForm} onClosed={focusInput} /> : null}
      {mcpPick.busy ? (
        <p className="flex items-center gap-1.5 px-2 pt-1 text-xs text-muted">
          <Loader2 className="size-3.5 shrink-0 animate-spin" aria-hidden />
          <span className="truncate">Getting {mcpPick.busy}</span>
          <button type="button" className="link" onClick={mcpPick.stop}>
            Stop
          </button>
        </p>
      ) : null}
      {mcpPick.note ? <p className="px-2 pt-1 text-xs text-muted">{mcpPick.note}</p> : null}
      <Picker name="Commands" {...slash} />
      <Picker name="Resources" {...at} />
      {/* The same elements in one row or two: another tree would take the
          focus out of the box while it is typed in. */}
      <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
        <ComposerPrimitive.Input
          rows={1}
          onHeightChange={(height) => {
            if (height > ONE_LINE) setWrapped(true);
          }}
          autoFocus
          disabled={!!blocked}
          dir="auto"
          submitMode={sendOnEnter ? "enter" : "ctrlEnter"}
          onPaste={pasteAsFile}
          onSelect={(event) => setCaret(event.currentTarget.selectionStart)}
          onKeyDown={(event) => {
            slash.onKeyDown(event);
            at.onKeyDown(event);
            // The box itself sends nothing while an answer is being written.
            if (!isRunning || event.defaultPrevented || event.nativeEvent.isComposing) return;
            const sends = event.key === "Enter" && !event.shiftKey && (sendOnEnter || event.ctrlKey || event.metaKey);
            if (!sends) return;
            event.preventDefault();
            enqueue();
          }}
          placeholder={blocked ?? (imageMode ? "Describe the image" : "Type a message…")}
          className={cn(
            "max-h-72 min-h-8 min-w-0 resize-none bg-transparent py-1 text-base leading-6 outline-none placeholder:text-faint disabled:cursor-not-allowed",
            "max-sm:basis-full max-sm:px-2",
            tall ? "basis-full px-2" : "sm:order-1 sm:flex-1",
          )}
        />
        <AddMenu
          imageRefusal={imageRefusal}
          filesOff={!!disabledReason || !!imageMode}
          samplingChanged={samplingChanged}
          onImage={startImage}
          onSystem={() => onCommand("system")}
          mcpPick={mcpPick}
          onClosed={focusInput}
        />
        <div className={cn("order-2 ml-auto flex min-w-0 items-center gap-1.5", !tall && "sm:max-w-[70%]")}>
          {controls}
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
          {isRunning && !isEmpty ? (
            <Button type="submit" variant="primary" size="round" className="size-8" aria-label="Send after this answer" title="Send after this answer">
              <ListPlus />
            </Button>
          ) : null}
          {isRunning ? (
            // Stop is both tiers: assistant-ui aborts the fetch, and the
            // adapter POSTs /v1/cancel with the request_id the server named
            // on the first chunk. It cancels on the server, not just here.
            <ComposerPrimitive.Cancel asChild>
              <Button variant="default" size="round" className="size-8" aria-label="Stop generating">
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
              className="size-8"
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
      </div>
    </ComposerPrimitive.Root>
  );
}
