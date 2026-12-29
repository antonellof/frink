import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import * as Popover from "@radix-ui/react-popover";
import { NavLink } from "react-router";
import {
  AppWindow,
  Archive,
  ArchiveRestore,
  Download,
  Ellipsis,
  Folder,
  Loader2,
  Pencil,
  Pin,
  PinOff,
  Square,
  Trash2,
} from "lucide-react";
import { GroupInput } from "@/components/group-input";
import { chatPath, openTab } from "@/lib/chat-tabs";
import { onChatCommand } from "@/lib/chat-commands";
import { conversationLabel, type ConversationSummary, type Filing } from "@/lib/conversations";
import { cn } from "@/lib/utils";
import { background } from "@/screens/chat/runs";

/** The store refuses a longer one. */
const MAX_TITLE = 200;

const ITEM =
  "flex w-full items-center gap-2.5 rounded-lg px-2.5 py-1.5 text-left text-sm hover:bg-inset [&_svg]:size-3.5 [&_svg]:shrink-0";

/** One saved chat in the sidebar, and what can be done with it. */
export function ConversationRow({
  entry,
  isActive,
  onNavigate,
  onRename,
  groups,
  onFile,
  onExport,
  onDelete,
  ticked,
  onTick,
}: {
  entry: ConversationSummary;
  isActive: boolean;
  onNavigate?: () => void;
  onRename: (title: string) => void;
  /** The names of the groups there are. */
  groups: readonly string[];
  onFile: (filing: Filing) => void;
  onExport: () => void;
  onDelete: () => void;
  /** Set while chats are being selected. */
  ticked?: boolean;
  onTick: () => void;
}) {
  const label = conversationLabel(entry);
  const isAnswering = useSyncExternalStore(background.subscribe, background.running).has(entry.id);
  const [open, setOpen] = useState(false);
  const [editing, setEditing] = useState<"name" | "group" | null>(null);
  // Deleting cannot be undone, so it takes a second press.
  const [sure, setSure] = useState(false);
  const row = useRef<HTMLLIElement>(null);

  // The keys for the open chat do what its menu does.
  useEffect(() => {
    if (!isActive) return;
    return onChatCommand((command) => {
      // The sidebar can be in the page twice, once out of sight.
      if (command === "models" || !row.current?.offsetParent) return;
      if (command === "rename") return setEditing("name");
      setOpen(true);
      setSure(true);
    });
  }, [isActive]);

  if (editing === "group")
    return (
      <li>
        <GroupInput
          group={entry.group ?? undefined}
          groups={groups}
          onDone={(group) => {
            setEditing(null);
            if (group !== null && group !== (entry.group ?? "")) onFile({ group });
          }}
        />
      </li>
    );

  if (editing === "name")
    return (
      <li>
        <input
          autoFocus
          defaultValue={label}
          maxLength={MAX_TITLE}
          aria-label="Chat name"
          onFocus={(e) => e.currentTarget.select()}
          onBlur={(e) => {
            setEditing(null);
            const text = e.currentTarget.value.trim();
            if (text && text !== label) onRename(text);
          }}
          onKeyDown={(e) => {
            if (e.nativeEvent.isComposing) return;
            if (e.key === "Enter") e.currentTarget.blur();
            if (e.key === "Escape") setEditing(null);
          }}
          className="h-8 w-full rounded-lg border border-line-strong bg-raised px-2 text-sm outline-none"
        />
      </li>
    );

  if (ticked !== undefined)
    return (
      <li>
        <label className="flex cursor-pointer items-center gap-2.5 rounded-lg px-2.5 py-1.5 text-sm hover:bg-inset/60">
          <input
            type="checkbox"
            checked={ticked}
            onChange={onTick}
            className="size-3.5 shrink-0 accent-ink"
          />
          <span className="truncate">{label}</span>
        </label>
      </li>
    );

  const act = (run: () => void) => () => {
    setOpen(false);
    run();
  };

  return (
    <li
      ref={row}
      className="group relative"
      onContextMenu={(e) => {
        e.preventDefault();
        setSure(false);
        setOpen(true);
      }}
    >
      <NavLink
        to={chatPath(entry.id)}
        onClick={(e) => {
          if (!e.metaKey && !e.ctrlKey) return onNavigate?.();
          e.preventDefault();
          openTab(entry.id);
        }}
        onAuxClick={(e) => {
          if (e.button !== 1) return;
          e.preventDefault();
          openTab(entry.id);
        }}
        title={label}
        className={cn(
          "block truncate rounded-lg border border-transparent py-1.5 pr-8 pl-2 text-sm",
          isActive
            ? "border-line bg-inset text-fg"
            : "text-muted hover:bg-inset hover:text-fg",
        )}
      >
        {isAnswering ? (
          <Loader2
            className="mr-1.5 inline size-3 animate-spin text-faint"
            aria-label="An answer is being written"
          />
        ) : null}
        {label}
        {entry.snippet ? (
          <span className="block truncate text-2xs font-normal text-faint">{entry.snippet}</span>
        ) : null}
      </NavLink>
      <Popover.Root
        open={open}
        onOpenChange={(next) => {
          setOpen(next);
          setSure(false);
        }}
      >
        <Popover.Trigger
          aria-label={`Options for ${label}`}
          className={cn(
            "absolute top-1/2 right-1.5 -translate-y-1/2 rounded-md p-1 text-faint transition-opacity hover:bg-raised hover:text-fg",
            "focus-visible:opacity-100 group-hover:opacity-100 data-[state=open]:opacity-100",
            // A touch screen has no hover to reveal it with.
            isActive ? "opacity-100" : "opacity-0 pointer-coarse:opacity-100",
          )}
        >
          <Ellipsis className="size-3.5" />
        </Popover.Trigger>
        <Popover.Portal>
          <Popover.Content
            align="start"
            sideOffset={4}
            collisionPadding={12}
            // Focus would otherwise go back to the trigger and out of the
            // name being edited.
            onCloseAutoFocus={(e) => e.preventDefault()}
            className="z-50 w-48 rounded-xl border border-line bg-raised p-1 shadow-pop data-[state=open]:animate-in data-[state=open]:fade-in-0 data-[state=open]:zoom-in-95"
          >
            {isAnswering ? (
              <button type="button" className={ITEM} onClick={act(() => background.stop(entry.id))}>
                <Square />
                Stop the answer
              </button>
            ) : null}
            {isActive ? null : (
              <button type="button" className={ITEM} onClick={act(() => openTab(entry.id))}>
                <AppWindow />
                Open in a new tab
              </button>
            )}
            <button type="button" className={ITEM} onClick={act(() => setEditing("name"))}>
              <Pencil />
              Rename
            </button>
            <button type="button" className={ITEM} onClick={act(() => onFile({ pinned: !entry.pinned }))}>
              {entry.pinned ? <PinOff /> : <Pin />}
              {entry.pinned ? "Unpin" : "Pin"}
            </button>
            <button type="button" className={ITEM} onClick={act(() => setEditing("group"))}>
              <Folder />
              {entry.group ? "Change group" : "Add to a group"}
            </button>
            <button
              type="button"
              className={ITEM}
              onClick={act(() => onFile({ archived: !entry.archived }))}
            >
              {entry.archived ? <ArchiveRestore /> : <Archive />}
              {entry.archived ? "Unarchive" : "Archive"}
            </button>
            <button type="button" className={ITEM} onClick={act(onExport)}>
              <Download />
              Export
            </button>
            <button
              type="button"
              className={cn(ITEM, "text-err", sure && "bg-err-soft font-medium")}
              onClick={sure ? act(onDelete) : () => setSure(true)}
            >
              <Trash2 />
              {sure ? "Delete for good?" : "Delete"}
            </button>
          </Popover.Content>
        </Popover.Portal>
      </Popover.Root>
    </li>
  );
}
