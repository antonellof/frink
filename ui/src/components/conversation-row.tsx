import { useState } from "react";
import * as Popover from "@radix-ui/react-popover";
import { NavLink } from "react-router";
import { Download, Ellipsis, Pencil, Trash2 } from "lucide-react";
import { conversationLabel, type ConversationSummary } from "@/lib/conversations";
import { cn } from "@/lib/utils";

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
  onExport,
  onDelete,
  ticked,
  onTick,
}: {
  entry: ConversationSummary;
  isActive: boolean;
  onNavigate?: () => void;
  onRename: (title: string) => void;
  onExport: () => void;
  onDelete: () => void;
  /** Set while chats are being selected. */
  ticked?: boolean;
  onTick: () => void;
}) {
  const label = conversationLabel(entry);
  const [open, setOpen] = useState(false);
  const [renaming, setRenaming] = useState(false);
  // Deleting cannot be undone, so it takes a second press.
  const [sure, setSure] = useState(false);

  if (renaming) {
    const finish = (value: string) => {
      setRenaming(false);
      const title = value.trim();
      if (title && title !== label) onRename(title);
    };
    return (
      <li>
        <input
          autoFocus
          defaultValue={label}
          maxLength={MAX_TITLE}
          aria-label="Chat name"
          onFocus={(e) => e.currentTarget.select()}
          onBlur={(e) => finish(e.currentTarget.value)}
          onKeyDown={(e) => {
            if (e.nativeEvent.isComposing) return;
            if (e.key === "Enter") e.currentTarget.blur();
            if (e.key === "Escape") setRenaming(false);
          }}
          className="h-8 w-full rounded-lg border border-line-strong bg-raised px-2 text-sm outline-none"
        />
      </li>
    );
  }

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
    <li className="group relative">
      <NavLink
        to={`/ui/chat/${encodeURIComponent(entry.id)}`}
        onClick={onNavigate}
        title={label}
        className={cn(
          "block truncate rounded-lg py-1.5 pr-8 pl-2.5 text-sm transition-colors",
          isActive
            ? "bg-inset font-medium text-fg"
            : "text-muted hover:bg-inset/60 hover:text-fg",
        )}
      >
        {label}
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
            className="z-50 w-44 rounded-xl border border-line bg-raised p-1 shadow-pop data-[state=open]:animate-in data-[state=open]:fade-in-0 data-[state=open]:zoom-in-95"
          >
            <button type="button" className={ITEM} onClick={act(() => setRenaming(true))}>
              <Pencil />
              Rename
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
