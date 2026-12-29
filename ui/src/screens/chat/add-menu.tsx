import { useRef, useState, useSyncExternalStore } from "react";
import * as Popover from "@radix-ui/react-popover";
import { useAui } from "@assistant-ui/react";
import {
  Camera,
  ChevronLeft,
  ChevronRight,
  Database,
  File as FileIcon,
  ImagePlus,
  MessageSquare,
  Plus,
  ScrollText,
  SlidersHorizontal,
  Wrench,
} from "lucide-react";
import { Link } from "react-router";
import { Button } from "@/components/ui/button";
import { mcp, offers, onMcpChange } from "@/lib/mcp-servers";
import { onPrefsChange, prefs } from "@/lib/prefs";
import { onToolChoice, toolChoice } from "@/lib/tool-choice";
import { CameraDialog } from "@/screens/chat/camera";
import { McpList } from "@/screens/chat/mcp-list";
import { ACCEPT } from "@/screens/chat/read-file";
import { offeredTools } from "@/screens/chat/tool-runs";
import { ToolsList } from "@/screens/chat/tools-menu";
import type { useMcpPick } from "@/screens/chat/use-mcp-pick";

const ITEM =
  "flex w-full items-center gap-3 rounded-lg px-2.5 py-2 text-left text-sm hover:bg-inset disabled:pointer-events-none disabled:opacity-50 [&_svg]:size-4 [&_svg]:shrink-0";

/** A phone's file picker has its camera in it already. */
const hasCamera = () =>
  !!navigator.mediaDevices?.getUserMedia && matchMedia("(pointer: fine)").matches;

/** How many tools the model is offered now. */
function useToolCount(): number {
  useSyncExternalStore(onToolChoice, toolChoice);
  useSyncExternalStore(onPrefsChange, prefs);
  useSyncExternalStore(onMcpChange, mcp);
  return offeredTools().length;
}

const PAGES = { tools: "Tools", prompts: "Prompts", resources: "Resources" };

/** Everything that goes with a message: files, tools, a system message. */
export function AddMenu({
  imageRefusal,
  filesOff,
  samplingChanged,
  onImage,
  onSystem,
  mcpPick,
  onClosed,
}: {
  /** Why the served model cannot be shown an image, or null. */
  imageRefusal: string | null;
  filesOff: boolean;
  /** Set away from the defaults: said here, or a strange answer has no
   * visible reason. */
  samplingChanged: boolean;
  onImage: () => void;
  onSystem: () => void;
  /** Gets what is picked from a tool server. */
  mcpPick: Pick<ReturnType<typeof useMcpPick>, "prompt" | "resource">;
  /** Gives the focus back to the box. */
  onClosed: () => void;
}) {
  const aui = useAui();
  const input = useRef<HTMLInputElement>(null);
  const [open, setOpen] = useState(false);
  const [page, setPage] = useState<keyof typeof PAGES | null>(null);
  const servers = useSyncExternalStore(onMcpChange, mcp);
  const prompts = offers(servers, "prompts");
  const resources = offers(servers, "resources");
  const [camera, setCamera] = useState(false);
  const toolCount = useToolCount();
  /** Something was picked, and has the focus now or gives it to the box. */
  const acted = useRef(false);
  const act = (run: () => void) => () => {
    acted.current = true;
    setOpen(false);
    run();
  };

  const pickMcp = (pick: () => void) =>
    act(() => {
      onClosed();
      pick();
    })();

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
      <Popover.Root
        open={open}
        onOpenChange={(next) => {
          setOpen(next);
          setPage(null);
        }}
      >
        <Popover.Trigger asChild>
          <Button
            type="button"
            size="round"
            className="size-8 border-transparent bg-inset"
            aria-label="Add files, tools and more"
            title="Add files, tools and more"
          >
            <Plus />
          </Button>
        </Popover.Trigger>
        <Popover.Portal>
          <Popover.Content
            align="start"
            side="top"
            sideOffset={14}
            collisionPadding={12}
            onCloseAutoFocus={(e) => {
              if (acted.current) e.preventDefault();
              acted.current = false;
            }}
            className={`z-50 max-h-[min(32rem,var(--radix-popover-content-available-height))] overflow-y-auto rounded-2xl border border-line bg-raised p-1.5 shadow-pop ${page ? "w-80" : "w-60"}`}
          >
            {page ? (
              <>
                <button type="button" className={ITEM} onClick={() => setPage(null)}>
                  <ChevronLeft />
                  {PAGES[page]}
                </button>
                {page === "tools" ? (
                  <ToolsList />
                ) : page === "prompts" ? (
                  <McpList offers={prompts} onPick={(from, item) => pickMcp(() => mcpPick.prompt(from, item))} />
                ) : (
                  <McpList offers={resources} onPick={(from, item) => pickMcp(() => mcpPick.resource(from, item))} />
                )}
              </>
            ) : (
              <>
                <button
                  type="button"
                  className={ITEM}
                  disabled={filesOff}
                  title={imageRefusal ? `Text files and PDFs. ${imageRefusal}` : "Images, text files and PDFs"}
                  onClick={() => {
                    setOpen(false);
                    input.current?.click();
                  }}
                >
                  <FileIcon />
                  Add files
                </button>
                {imageRefusal || !hasCamera() ? null : (
                  <button type="button" className={ITEM} disabled={filesOff} onClick={act(() => setCamera(true))}>
                    <Camera />
                    Take a photo
                  </button>
                )}
                <button type="button" className={ITEM} onClick={act(onImage)}>
                  <ImagePlus />
                  Create an image
                </button>
                <button type="button" className={ITEM} onClick={() => setPage("tools")}>
                  <Wrench />
                  Tools
                  <span className="ml-auto text-xs text-faint">{toolCount ? `${toolCount} on` : null}</span>
                  <ChevronRight className="text-faint" />
                </button>
                {prompts.length ? (
                  <button type="button" className={ITEM} onClick={() => setPage("prompts")}>
                    <ScrollText />
                    Prompts
                    <ChevronRight className="ml-auto text-faint" />
                  </button>
                ) : null}
                {resources.length ? (
                  <button type="button" className={ITEM} disabled={filesOff} onClick={() => setPage("resources")}>
                    <Database />
                    Resources
                    <ChevronRight className="ml-auto text-faint" />
                  </button>
                ) : null}
                <button type="button" className={ITEM} onClick={act(onSystem)}>
                  <MessageSquare />
                  System message
                </button>
                <Link to="#settings/sampling" className={ITEM} onClick={() => setOpen(false)}>
                  <SlidersHorizontal />
                  Sampling
                  {samplingChanged ? <span className="ml-auto text-xs text-warn">changed</span> : null}
                </Link>
              </>
            )}
          </Popover.Content>
        </Popover.Portal>
      </Popover.Root>
      <input
        ref={input}
        type="file"
        multiple
        hidden
        aria-label="Files to add"
        accept={ACCEPT}
        onChange={(e) => void add(e.currentTarget)}
      />
      <CameraDialog open={camera} onOpenChange={setCamera} onClosed={onClosed} />
    </>
  );
}
