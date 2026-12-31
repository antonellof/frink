import { useRef, useState } from "react";
import * as Popover from "@radix-ui/react-popover";
import {
  Archive,
  ArchiveRestore,
  Download,
  Ellipsis,
  Folder,
  ListChecks,
  Pin,
  PinOff,
  Trash2,
  Upload,
  type LucideIcon,
} from "lucide-react";
import { Confirm } from "@/components/ui/confirm";
import { GroupInput } from "@/components/group-input";
import type { Filing } from "@/lib/conversations";
import { cn } from "@/lib/utils";

const ITEM =
  "flex w-full items-center gap-2.5 rounded-lg px-2.5 py-1.5 text-left text-sm hover:bg-inset disabled:opacity-50 [&_svg]:size-3.5 [&_svg]:shrink-0";

/** What can be done with all the chats at once. */
export function LibraryMenu({
  count,
  onSelect,
  onExport,
  onImport,
  onDelete,
}: {
  count: number;
  onSelect: () => void;
  onExport: () => void;
  onImport: (file: File) => void;
  onDelete: () => void;
}) {
  const [open, setOpen] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const picker = useRef<HTMLInputElement>(null);
  const act = (run: () => void) => () => {
    setOpen(false);
    run();
  };

  return (
    <>
      <Popover.Root open={open} onOpenChange={setOpen}>
        <Popover.Trigger
          aria-label="Options for all chats"
          className="rounded-md p-1 text-faint hover:bg-inset hover:text-fg"
        >
          <Ellipsis className="size-3.5" />
        </Popover.Trigger>
        <Popover.Portal>
          <Popover.Content
            align="start"
            sideOffset={4}
            collisionPadding={12}
            className="z-50 w-52 rounded-xl border border-line bg-raised p-1 shadow-pop"
          >
            <button type="button" className={ITEM} disabled={!count} onClick={act(onSelect)}>
              <ListChecks />
              Select chats
            </button>
            <button type="button" className={ITEM} disabled={!count} onClick={act(onExport)}>
              <Download />
              Export all
            </button>
            <button type="button" className={ITEM} onClick={() => {
                setOpen(false);
                picker.current?.click();
              }}>
              <Upload />
              Import
            </button>
            <button
              type="button"
              className={cn(ITEM, "text-err")}
              disabled={!count}
              onClick={act(() => setDeleting(true))}
            >
              <Trash2 />
              Delete all
            </button>
          </Popover.Content>
        </Popover.Portal>
      </Popover.Root>
      <Confirm
        open={deleting}
        title="Delete all chats?"
        action={`Delete all ${count}`}
        onConfirm={onDelete}
        onClose={() => setDeleting(false)}
      >
        Every chat, the archived ones too, is deleted from the server. This cannot be undone. Export all, in the same
        menu, keeps a copy.
      </Confirm>
      <input
        ref={picker}
        type="file"
        accept=".jsonl,.json,.zip"
        aria-label="A file of chats"
        hidden
        onChange={(e) => {
          const file = e.target.files?.[0];
          e.target.value = "";
          if (file) onImport(file);
        }}
      />
    </>
  );
}

/** What can be done with the chats that were ticked. */
export function SelectionBar({
  ids,
  allPinned,
  allArchived,
  groups,
  onFile,
  onExport,
  onDelete,
  onDone,
}: {
  ids: readonly string[];
  /** Then the button undoes it. */
  allPinned: boolean;
  allArchived: boolean;
  /** The names of the groups there are. */
  groups: readonly string[];
  onFile: (filing: Filing) => void;
  onExport: () => void;
  onDelete: () => void;
  onDone: () => void;
}) {
  const count = ids.length;
  const [deleting, setDeleting] = useState(false);
  const [grouping, setGrouping] = useState(false);
  const button = "rounded-md px-2 py-1 hover:bg-inset disabled:opacity-50 [&_svg]:size-4";
  const icon = (label: string, Icon: LucideIcon, run: () => void) => (
    <button type="button" className={button} disabled={!count} aria-label={label} onClick={run}>
      <Icon />
    </button>
  );
  if (grouping)
    return (
      <GroupInput
        groups={groups}
        onDone={(group) => {
          setGrouping(false);
          if (group !== null) onFile({ group });
        }}
      />
    );
  return (
    <div className="flex items-center gap-0.5 rounded-lg border border-line bg-raised p-1 text-xs">
      {icon(allPinned ? "Unpin" : "Pin", allPinned ? PinOff : Pin, () => onFile({ pinned: !allPinned }))}
      {icon("Put in a group", Folder, () => setGrouping(true))}
      {icon(allArchived ? "Unarchive" : "Archive", allArchived ? ArchiveRestore : Archive, () =>
        onFile({ archived: !allArchived }),
      )}
      {icon("Export", Download, onExport)}
      <button
        type="button"
        className={cn(button, "text-err")}
        disabled={!count}
        onClick={() => setDeleting(true)}
      >
        Delete {count || ""}
      </button>
      <Confirm
        open={deleting && count > 0}
        title={count === 1 ? "Delete this chat?" : `Delete ${count} chats?`}
        onConfirm={onDelete}
        onClose={() => setDeleting(false)}
      >
        {count === 1 ? "It is" : "They are"} deleted from the server, with all messages. This cannot be undone.
      </Confirm>
      <span className="flex-1" />
      <button type="button" className={button} onClick={onDone}>
        Done
      </button>
    </div>
  );
}
