import { useState, useSyncExternalStore, type FC } from "react";
import {
  ActionBarPrimitive,
  BranchPickerPrimitive,
  ComposerPrimitive,
  ErrorPrimitive,
  MessagePrimitive,
  ThreadPrimitive,
  useAui,
  useAuiState,
} from "@assistant-ui/react";
import {
  ArrowDown,
  Box,
  ChevronLeft,
  ChevronRight,
  CircleAlert,
  Clock,
  Gauge,
  WholeWord,
  CodeXml,
  Copy,
  Pencil,
  Play,
  RefreshCw,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { ModelIcon } from "@/components/model-icon";
import { ModelLabel } from "@/components/model-label";
import { Progress } from "@/components/ui/progress";
import { ImageView } from "@/components/ui/image-view";
import { attachedTo, type Carrier } from "@/lib/attachments";
import { useSeconds } from "@/lib/use-seconds";
import { answerPhase, promptPhase, statsOf, type AnswerStats, type Phase } from "@/lib/answer-stats";
import { fmtDuration, fmtInt, fmtMs } from "@/lib/format";
import { rateLine, readingLine, readLive } from "@/lib/live-answer";
import { onPrefsChange, prefs } from "@/lib/prefs";
import { MODEL_KEY } from "@/lib/chat-context";
import { summaryKeeps } from "@/lib/compact";
import { EDITED_KEY } from "@/lib/edit-turn";
import { parseThought, THOUGHT_KEY } from "@/lib/thought";
import { isAsking, readSteps } from "@/lib/tools";
import { cn } from "@/lib/utils";
import { MessageAttachment } from "@/screens/chat/attachments";
import { Composer, type ComposerProps } from "@/screens/chat/composer";
import { EditComposer } from "@/screens/chat/edit-composer";
import { GalleryContext } from "@/screens/chat/gallery-context";
import { MessageMenu } from "@/screens/chat/message-menu";
import { MarkdownText } from "@/screens/chat/markdown";
import { RegenerateWith } from "@/screens/chat/regenerate-with";
import { ReasoningPart } from "@/screens/chat/reasoning";
import { SummaryMessage } from "@/screens/chat/summary-message";
import { ToolSteps } from "@/screens/chat/tool-steps";
import { TurnButtons } from "@/screens/chat/turn-actions";
import {
  canContinue,
  continuationRun,
  DRAWING_KEY,
  partsText,
} from "@/screens/chat/runtime";

// The transcript, the composer, autoscroll, branching and the abort
// signal are assistant-ui's. What is written here is presentation plus
// the one thing that is genuinely frink's: the stat line under an
// answer, which is the server's `usage` and nothing else.
//
// Note what is NOT used: `useMessageTiming()`. assistant-ui measures its
// own stream client-side and would happily hand over a `tokensPerSecond`.
// That number cannot separate prefill from decode and would read a
// 50 tok/s model as 5 on a long prompt. No speed printed here comes from
// a client clock, by construction. The one client clock there is
// measures something `usage` cannot: how long the model THOUGHT, which
// is the gap between two deltas of the stream (`lib/thought.ts`).

const usePrefs = () => useSyncExternalStore(onPrefsChange, prefs);

function useStats(): AnswerStats | undefined {
  return useAuiState((s) => statsOf(s.message));
}

/** An answer the image server was drawing, or had been when stopped. */
function useDrawing(): boolean {
  return useAuiState((s) => !!s.message.metadata.custom?.[DRAWING_KEY]);
}

const OUTCOME_LABEL: Record<AnswerStats["outcome"], string | null> = {
  ok: null,
  length: "cut off at the token limit",
  "stopped-by-you": "stopped by you",
  "stopped-by-server": "stopped",
  error: "failed",
};

/** What an answer holds, and a run that writes on from it. */
function useContinue() {
  const aui = useAui();
  const content = useAuiState((s) => s.message.content);
  // The clock goes with the thought: a continuation that resumes
  // inside it keeps counting from here rather than from zero.
  const thought = parseThought(
    useAuiState((s) => s.message.metadata.custom?.[THOUGHT_KEY]),
  );
  const custom = useAuiState((s) => s.message.metadata.custom);
  const from = {
    ...partsText(content),
    steps: readSteps(custom),
    ...(thought?.state === "done" ? { thoughtMs: thought.ms } : {}),
  };
  return { from, run: () => aui.message.reload({ runConfig: continuationRun(from) }) };
}

/**
 * The state that used to be silence, and the way out of it.
 *
 * A reasoning model that runs out of `max_tokens` inside its thought
 * returns thinking and no answer, and the transcript showed exactly
 * that: a "Thinking" block and then nothing, with no indication that
 * anything had been cut. This says so, and offers to carry on.
 *
 * Continue is a reload -- assistant-ui's own regenerate -- carrying the
 * partial parts in its run config, so the adapter sends them back as
 * the trailing assistant turn with `continue_final_message` and seeds
 * the new message with them. The cut-off version stays reachable as
 * the previous branch, the same way a regenerated answer does; nothing
 * is overwritten.
 */
function CutOff() {
  const { from, run } = useContinue();
  const stats = useStats();
  const isRunning = useAuiState((s) => s.thread.isRunning);
  const drawing = useDrawing();
  if (!stats || !canContinue(stats.outcome)) return null;
  // Half an image is nothing to carry on from; Regenerate starts again.
  if (drawing)
    return <p className="mt-1 text-sm text-muted">Stopped before the image was ready.</p>;

  const generated = stats.usage?.completion_tokens;
  const detail =
    stats.outcome === "length"
      ? `The token limit ran out${
          typeof generated === "number"
            ? ` after ${fmtInt(generated)} tokens`
            : ""
        }${
          from.reasoning && !from.text
            ? ", inside the model's thinking, so there is no answer yet"
            : ", so this answer is incomplete"
        }. Raise max_tokens in Settings, or carry on from here.`
      : "This answer was stopped before it finished.";

  return (
    <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1.5 rounded-lg border border-warn/35 bg-warn-soft px-3 py-2 text-xs text-warn">
      <span className="min-w-0 flex-1">{detail}</span>
      <Button
        variant="default"
        size="sm"
        disabled={isRunning}
        onClick={run}
      >
        <Play />
        Continue
      </Button>
    </div>
  );
}

/** Edit and Continue, for an answer in words. */
function TextActions() {
  const { from, run } = useContinue();
  const stats = useStats();
  const isLast = useAuiState((s) => s.message.isLast);
  const hasImage = useAuiState((s) => s.message.content.some((part) => part.type === "image"));
  const drawing = useDrawing();
  if (drawing || hasImage || stats?.outcome === "error") return null;
  return (
    <>
      <ActionBarPrimitive.Edit asChild>
        <Button variant="ghost" size="iconSm" aria-label="Edit answer" title="Edit answer">
          <Pencil />
        </Button>
      </ActionBarPrimitive.Edit>
      {/* A cut-off answer has the same button, and the reason, above. */}
      {isLast && from.text && !(stats && canContinue(stats.outcome)) ? (
        <Button
          variant="ghost"
          size="iconSm"
          aria-label="Continue the answer"
          title="Continue: the model writes on from the end of this answer"
          onClick={run}
        >
          <Play />
        </Button>
      ) : null}
    </>
  );
}

/** Tokens, time and speed, each with its sign. */
function PhaseNumbers({ phase: { tokens, ms, rate } }: { phase: Phase }) {
  const numbers = [
    { icon: WholeWord, text: `${fmtInt(tokens)} tokens` },
    ms !== null && { icon: Clock, text: ms < 100 ? fmtMs(ms) : `${(ms / 1000).toFixed(1)}s` },
    rate !== null && { icon: Gauge, text: `${rate.toFixed(1)} t/s` },
  ].filter((one) => !!one);
  return numbers.map(({ icon: Icon, text }) => (
    <span key={text} className="flex items-center gap-1.5">
      <Icon className="size-3.5" aria-hidden />
      {text}
    </span>
  ));
}

/**
 * How fast the prompt was read, under the message that sent it. The numbers
 * are in the answer's `usage`. An answer that used tools read more than this
 * message, and more than once, so it has none here.
 */
function PromptLine() {
  const { showStats } = usePrefs();
  const answer = useAuiState((s) => s.thread.messages[s.message.index + 1]);
  if (!showStats || answer?.role !== "assistant" || readSteps(answer.metadata.custom).length)
    return null;
  const phase = promptPhase(statsOf(answer)?.usage);
  return phase ? (
    <div
      className="mt-1 flex flex-wrap justify-end gap-x-4 gap-y-1.5 px-2 text-xs text-muted tabular-nums"
      title="Reading the prompt: this message and what comes before it, without what the server still held. Measured by the server."
    >
      <PhaseNumbers phase={phase} />
    </div>
  ) : null;
}

function StatLine() {
  const stats = useStats();
  const drawing = useDrawing();
  const { showStats } = usePrefs();
  const model = useAuiState((s) => s.message.metadata.custom?.[MODEL_KEY]);
  const edited = useAuiState((s) => !!s.message.metadata.custom?.[EDITED_KEY]);
  if ((!stats && !edited) || drawing) return null;
  const said = [edited && "edited by you", stats && OUTCOME_LABEL[stats.outcome]].filter(Boolean);
  const phase = showStats ? answerPhase(stats?.usage) : null;
  if (typeof model !== "string" && !said.length && !phase) return null;
  return (
    <div
      className="mt-4 flex flex-wrap items-center gap-x-4 gap-y-1.5 text-xs text-muted tabular-nums"
      title={[
        showStats && stats?.line,
        "Measured by the server, not by this page.",
        stats?.requestId && `Request ${stats.requestId}`,
      ]
        .filter(Boolean)
        .join("\n")}
    >
      {typeof model === "string" ? (
        <span className="flex h-6 min-w-0 items-center gap-1.5 rounded-md bg-inset/60 px-1.5">
          <ModelIcon model={model} className="size-3.5 rounded-sm">
            <Box className="size-3.5 shrink-0" aria-hidden />
          </ModelIcon>
          <ModelLabel id={model} quant />
        </span>
      ) : null}
      {phase ? <PhaseNumbers phase={phase} /> : null}
      {said.length ? <span>{said.join(" · ")}</span> : null}
    </div>
  );
}

/** How fast the answer is coming, while it does. */
function LiveRate() {
  const { showStats } = usePrefs();
  const line = useAuiState((s) =>
    s.message.status?.type === "running" ? rateLine(readLive(s.message.metadata.custom)) : null,
  );
  return showStats && line ? (
    <p className="mt-2 font-mono text-2xs leading-relaxed text-faint tabular-nums">{line}</p>
  ) : null;
}

/** What an answer shows before there is any of it. */
function Waiting() {
  const waiting = useAuiState(
    (s) => s.message.status?.type === "running" && !s.message.content.length,
  );
  // A call that waits for a yes says so itself.
  const asking = useAuiState((s) => isAsking(s.message.metadata.custom));
  return waiting && !asking ? <WaitingNow /> : null;
}

function WaitingNow() {
  const drawing = useDrawing();
  const live = useAuiState((s) => readLive(s.message.metadata.custom));
  const seconds = useSeconds();
  const reading = drawing ? null : readingLine(live, seconds);
  if (reading)
    return (
      <div role="status" className="mt-2 max-w-xs space-y-1.5">
        <p className="text-xs text-muted">
          {reading.text}
          {seconds ? <span aria-hidden> · {fmtDuration(seconds)}</span> : null}
        </p>
        <Progress fraction={reading.done} label="Reading the prompt" />
      </div>
    );
  return drawing ? (
    <div
      role="status"
      className="grid aspect-square w-full max-w-sm animate-pulse place-items-center rounded-xl border border-line bg-inset text-xs text-muted"
    >
      Creating the image…
    </div>
  ) : (
    <span
      role="status"
      aria-label="Waiting for the first token"
      className="mt-2 block size-2.5 animate-pulse rounded-full bg-fg"
    />
  );
}

const AnswerImage: FC<{ image: string; filename?: string }> = ({ image, filename }) => (
  <ImageView
    src={image}
    name={filename ?? "image"}
    className="max-h-[70vh] max-w-full sm:max-w-md"
  />
);

function BranchPicker({ className }: { className?: string }) {
  return (
    <BranchPickerPrimitive.Root
      hideWhenSingleBranch
      className={cn("flex items-center gap-0.5 text-faint", className)}
    >
      <BranchPickerPrimitive.Previous asChild>
        <Button variant="ghost" size="iconSm" aria-label="Previous version">
          <ChevronLeft />
        </Button>
      </BranchPickerPrimitive.Previous>
      <span className="font-mono text-2xs">
        <BranchPickerPrimitive.Number /> / <BranchPickerPrimitive.Count />
      </span>
      <BranchPickerPrimitive.Next asChild>
        <Button variant="ghost" size="iconSm" aria-label="Next version">
          <ChevronRight />
        </Button>
      </BranchPickerPrimitive.Next>
    </BranchPickerPrimitive.Root>
  );
}

/** The typed words. A turn that is only a file has none, and no bubble. */
function Bubble() {
  const empty = useAuiState((s) => !partsText(s.message.content).text.trim());
  if (empty) return null;
  return (
    <div
      dir="auto"
      className="max-w-[85%] rounded-2xl border border-line bg-inset px-4 py-2 text-base text-fg"
    >
      <MessagePrimitive.Parts />
    </div>
  );
}

const UserMessage: FC = () => (
  <MessageMenu>
  <MessagePrimitive.Root className="group flex w-full flex-col items-end gap-1 pt-4">
    <div className="flex max-w-full flex-wrap justify-end gap-2 empty:hidden">
      <MessagePrimitive.Attachments components={{ Attachment: MessageAttachment }} />
    </div>
    <Bubble />
    <PromptLine />
    <div data-commands className="flex items-center gap-0.5 opacity-0 transition-opacity group-focus-within:opacity-100 group-hover:opacity-100">
      <BranchPicker />
      <ActionBarPrimitive.Root>
        <ActionBarPrimitive.Copy asChild>
          <Button variant="ghost" size="iconSm" aria-label="Copy message">
            <Copy />
          </Button>
        </ActionBarPrimitive.Copy>
        <ActionBarPrimitive.Edit asChild>
          <Button variant="ghost" size="iconSm" aria-label="Edit message">
            <Pencil />
          </Button>
        </ActionBarPrimitive.Edit>
      </ActionBarPrimitive.Root>
      <TurnButtons />
    </div>
  </MessagePrimitive.Root>
  </MessageMenu>
);

/** An answer as the model wrote it, its Markdown not drawn. */
const RawText: FC<{ text: string }> = ({ text }) => (
  <pre className="font-mono text-code whitespace-pre-wrap break-words">{text}</pre>
);

const AssistantMessage: FC = () => {
  const [raw, setRaw] = useState(false);
  const isSummary = useAuiState((s) => summaryKeeps(s.message.metadata.custom) !== undefined);
  if (isSummary)
    return (
      <MessagePrimitive.Root>
        <SummaryMessage />
        <MessagePrimitive.Error>
          <ErrorPrimitive.Message className="mt-1 text-sm whitespace-pre-wrap text-err" />
        </MessagePrimitive.Error>
      </MessagePrimitive.Root>
    );
  return (
    <MessageMenu>
    <MessagePrimitive.Root className="group flex w-full flex-col gap-1">
      <div className="min-w-0">
        <ToolSteps />
        <MessagePrimitive.Parts
          components={{
            Text: raw ? RawText : MarkdownText,
            Reasoning: ReasoningPart,
            Image: AnswerImage,
          }}
        />
        <Waiting />
      </div>

      <MessagePrimitive.Error>
        <div className="mt-2 flex items-start gap-2 rounded-lg border border-err/35 bg-err-soft px-3 py-2 text-sm text-err">
          <CircleAlert className="mt-0.5 size-4 shrink-0" aria-hidden />
          <ErrorPrimitive.Message className="min-w-0 whitespace-pre-wrap" />
        </div>
      </MessagePrimitive.Error>

      <CutOff />
      <LiveRate />
      <StatLine />

      <div data-commands className="mt-1 -ml-1.5 flex items-center gap-0.5">
        <ActionBarPrimitive.Root
          hideWhenRunning
          autohide="not-last"
          className="flex items-center gap-0.5"
        >
          <ActionBarPrimitive.Copy asChild>
            <Button variant="ghost" size="iconSm" aria-label="Copy answer">
              <Copy />
            </Button>
          </ActionBarPrimitive.Copy>
          <ActionBarPrimitive.Reload asChild>
            <Button variant="ghost" size="iconSm" aria-label="Regenerate">
              <RefreshCw />
            </Button>
          </ActionBarPrimitive.Reload>
          <RegenerateWith />
          <TextActions />
          <TurnButtons canFork />
          <Button
            variant="ghost"
            size="iconSm"
            aria-pressed={raw}
            aria-label="Show the text as written"
            title="Show the text as written"
            onClick={() => setRaw(!raw)}
          >
            <CodeXml />
          </Button>
        </ActionBarPrimitive.Root>
        <BranchPicker />
      </div>
    </MessagePrimitive.Root>
    </MessageMenu>
  );
};

function Greeting({ sees }: { sees: boolean }) {
  return (
    <div className="px-4 pb-4 text-center">
      <h1 className="text-2xl font-semibold tracking-tight">Hello there</h1>
      <p className="mt-2 text-lg text-muted">
        Type a message or upload {sees ? "images and files" : "files"} to get started
      </p>
    </div>
  );
}

export function Thread({
  composer,
  note,
  footer,
}: {
  composer: ComposerProps;
  /** Said above the messages. */
  note?: React.ReactNode;
  footer?: React.ReactNode;
}) {
  const { followAnswer } = usePrefs();
  const aui = useAui();
  const isEmpty = useAuiState((s) => s.thread.messages.length === 0);
  const [images] = useState(
    () => () =>
      aui.thread
        .getState()
        .messages.flatMap((message) => attachedTo(message as Carrier))
        .filter((file) => file.kind === "image"),
  );
  return (
    <GalleryContext value={images}>
    <ThreadPrimitive.Root className="flex h-full min-h-0 flex-col bg-bg">
      {/* A file can be dropped anywhere on the chat, not only on the box. */}
      <ComposerPrimitive.AttachmentDropzone className="group/drop relative flex min-h-0 flex-1 flex-col">
        <div className="pointer-events-none absolute inset-3 z-20 hidden place-items-center rounded-2xl border-2 border-dashed border-line-strong bg-raised/90 text-sm font-medium group-data-[dragging=true]/drop:grid">
          Drop images or text files to add them
        </div>
        {/* A question goes to the top and its answer grows below it, so a
            long answer never pushes the question out of sight. */}
        <ThreadPrimitive.Viewport
          turnAnchor={followAnswer ? "bottom" : "top"}
          // A new chat has its box in the middle of the page.
          className={cn("relative flex min-h-0 flex-1 flex-col overflow-y-auto", isEmpty && "justify-center")}
        >
          <div className={cn("mx-auto flex w-full max-w-3xl flex-col gap-3 px-4", // Under the experts' button where the column is as wide as the chat.
            !isEmpty && "flex-1 pt-14 pb-6 xl:pt-0")}>
            {note}
            {isEmpty ? <Greeting sees={!composer.imageRefusal} /> : null}
            <ThreadPrimitive.Messages
              components={{
                UserMessage,
                EditComposer,
                AssistantMessage,
              }}
            />
          </div>

          <ThreadPrimitive.ViewportFooter className={cn(
              "sticky bottom-0 z-10 w-full bg-linear-to-t from-bg via-bg to-transparent pt-4",
              // Above the middle by the height of what is not there.
              isEmpty ? "mb-[8dvh]" : "mt-auto",
            )}>
            <div className="mx-auto w-full max-w-3xl px-4 pb-3">
              <div className="relative">
                <ThreadPrimitive.ScrollToBottom asChild>
                  <Button
                    variant="default"
                    size="iconSm"
                    aria-label="Scroll to latest"
                    className="absolute -top-9 left-1/2 -translate-x-1/2 rounded-full shadow-pop disabled:invisible"
                  >
                    <ArrowDown />
                  </Button>
                </ThreadPrimitive.ScrollToBottom>
              </div>
              <Composer {...composer} />
              {footer ? <div className="mt-2">{footer}</div> : null}
            </div>
          </ThreadPrimitive.ViewportFooter>
        </ThreadPrimitive.Viewport>
      </ComposerPrimitive.AttachmentDropzone>
    </ThreadPrimitive.Root>
    </GalleryContext>
  );
}
