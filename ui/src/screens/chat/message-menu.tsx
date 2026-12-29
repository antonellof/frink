import { useRef, useState, type MouseEvent, type ReactNode } from "react";
import * as Popover from "@radix-ui/react-popover";

/** On these the browser's own menu says more. */
const NATIVE = "a, button, img, svg, video, pre, code, input, textarea, [contenteditable]";

type Open = { x: number; y: number; commands: HTMLButtonElement[] };

/**
 * A message's commands under the right mouse button.
 *
 * They are the icons below it, by name: read when the menu opens and pressed
 * when chosen, so the two cannot come to differ. Selected text keeps the
 * browser's menu.
 */
export function MessageMenu({ children }: { children: ReactNode }) {
  const root = useRef<HTMLDivElement>(null);
  const [open, setOpen] = useState<Open | null>(null);
  const at = useRef({ getBoundingClientRect: () => new DOMRect() });

  const onContextMenu = (event: MouseEvent) => {
    const selected = window.getSelection();
    if (selected?.toString().trim() && selected.containsNode(event.currentTarget, true)) return;
    if (event.target instanceof Element && event.target.closest(NATIVE)) return;
    const commands = [
      ...(root.current?.querySelectorAll<HTMLButtonElement>(
        "[data-commands] button[aria-label]:not(:disabled)",
      ) ?? []),
    ];
    if (!commands.length) return;
    event.preventDefault();
    const { clientX: x, clientY: y } = event;
    at.current.getBoundingClientRect = () => new DOMRect(x, y, 0, 0);
    setOpen({ x, y, commands });
  };

  return (
    <div ref={root} className="contents" onContextMenu={onContextMenu}>
      {children}
      <Popover.Root open={!!open} onOpenChange={(next) => !next && setOpen(null)}>
        <Popover.Anchor virtualRef={at} />
        <Popover.Portal>
          <Popover.Content
            // Opened again elsewhere, it is another menu.
            key={open ? `${open.x},${open.y}` : ""}
            role="menu"
            side="bottom"
            align="start"
            collisionPadding={12}
            onCloseAutoFocus={(e) => e.preventDefault()}
            className="z-50 w-56 rounded-xl border border-line bg-raised p-1 shadow-pop data-[state=open]:animate-in data-[state=open]:fade-in-0"
          >
            {open?.commands.map((command) => (
              <button
                key={command.getAttribute("aria-label")}
                type="button"
                role="menuitem"
                onClick={() => {
                  setOpen(null);
                  // After the menu has given the focus back.
                  setTimeout(() => {
                    command.focus();
                    command.click();
                  });
                }}
                className="flex w-full items-center gap-2.5 rounded-lg px-2.5 py-1.5 text-left text-sm hover:bg-inset"
              >
                <Sign of={command} />
                {command.getAttribute("aria-label")}
              </button>
            ))}
          </Popover.Content>
        </Popover.Portal>
      </Popover.Root>
    </div>
  );
}

/** A copy of the icon a command has. */
function Sign({ of }: { of: HTMLElement }) {
  return (
    <span
      aria-hidden
      className="grid size-3.5 place-items-center [&_svg]:size-3.5"
      ref={(box) => {
        const icon = of.querySelector("svg")?.cloneNode(true);
        if (box && icon) box.replaceChildren(icon);
      }}
    />
  );
}
