import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  useSyncExternalStore,
  type RefObject,
} from "react";
import { AssistantRuntimeProvider, useAui, useAuiState } from "@assistant-ui/react";
import { Link, useNavigate, useOutletContext, useParams } from "react-router";
import { History } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Notice } from "@/components/ui/feedback";
import { prefs } from "@/lib/prefs";
import { contextTokens, nearlyFull } from "@/lib/chat-context";
import { routes } from "@/lib/api";
import type { HealthState } from "@/lib/use-health";
import { useLatest } from "@/lib/use-latest";
import { cutForSummary } from "@/lib/compact";
import { sendsImages } from "@/lib/history-wire";
import {
  imageServer,
  lastImageRequest,
  onImageServerChange,
  type ImageRequest,
} from "@/lib/image-server";
import { ChatSystemDialog, ChatSystemNote } from "@/screens/chat/chat-system";
import { useChatSystem } from "@/screens/chat/use-chat-system";
import { ContextGauge } from "@/screens/chat/context-gauge";
import { ExpertsButton, ExpertsPanel } from "@/screens/chat/experts-panel";
import { useExpertsPanel } from "@/screens/chat/use-experts-panel";
import { TurnContext } from "@/screens/chat/turn-context";
import { ModelSwitcher } from "@/screens/chat/model-switcher";
import { ThinkControl } from "@/screens/chat/think-control";
import { useServingModel, type Serving } from "@/screens/chat/serving";
import { loadThink, onSamplingChange, sampling as storedSampling, saveThink, setSampling } from "@/screens/chat/settings";
import { Thread } from "@/screens/chat/thread";
import { useModelTitle } from "@/screens/chat/use-model-title";
import { useDraft, useLinkedText } from "@/screens/chat/use-draft";
import { ModelsContext, useModels } from "@/screens/chat/use-models";
import {
  DEFAULT_SAMPLING,
  summaryRun,
  toTurns,
  useFrinkRuntime,
  type Sampling,
} from "@/screens/chat/runtime";
import { settingsFor } from "@/lib/sampling-wire";
import {
  useTranscript,
  type Transcript,
} from "@/screens/chat/persistence";
import { conversationLabel } from "@/lib/conversations";
import { chatPath, hasTabs, openTab } from "@/lib/chat-tabs";
import { NEW_CHAT } from "@/lib/drafts";
import { onChatCommand } from "@/lib/chat-commands";
import { currentLevel, rememberLevel, thinkLevels, type ThinkLevel } from "@/lib/think-gears";
import { describeAway, RESUME_WINDOW_MS } from "@/lib/entry-state";
import { useExpertsOffer } from "@/lib/use-experts";
import { useTabActivity } from "@/lib/use-tab-activity";

/** Why the served model cannot be shown an image, or null when it can. */
function imageRefusalOf(serving: Serving): string | null {
  if (serving.vision) return null;
  return serving.modelId
    ? `${serving.label} cannot read images. Pick a model marked "reads images" in the model menu.`
    : "No model is loaded.";
}

/** Whether an answer is drawn with other settings than the defaults. */
function changedSampling(now: Sampling): boolean {
  // Neither is a sampler, and a reset leaves both.
  const defaults: Sampling = { ...DEFAULT_SAMPLING, system: now.system, model: now.model };
  return (Object.keys(defaults) as (keyof Sampling)[]).some(
    (key) => JSON.stringify(now[key]) !== JSON.stringify(defaults[key]),
  );
}

function ChatInner({
  sampling,
  level,
  setLevel,
  serving,
  refreshServing,
  systemRef,
  stall,
  transport,
  transcript,
  fileError,
  conversationId,
}: {
  sampling: Sampling;
  level: ThinkLevel | null;
  setLevel: (id: string) => void;
  serving: Serving;
  refreshServing: () => Promise<void>;
  /** Where the runtime reads the chat's own system prompt. */
  systemRef: RefObject<string | null>;
  stall: string | null;
  transport: string | null;
  transcript: Transcript;
  fileError: string | null;
  conversationId: string | null;
}) {
  const disabledReason = serving.modelId
    ? null
    : serving.error
      ? `Could not read ${routes.models}: ${serving.error}`
      : "No model is loaded — pick one from the model menu before sending.";
  // A load in flight pauses the composer: a message sent now would be
  // answered by whichever checkpoint happened to be in when it landed.
  const models = useModels(refreshServing);
  const loadingModel = models.loading;
  const imageRefusal = imageRefusalOf(serving);
  // The whole transcript goes with every message, so an image further up
  // would be sent to a model that refuses it.
  const holdsImages = useAuiState((s) => sendsImages(toTurns(s.thread.messages)));
  const blindTo = holdsImages && serving.modelId && imageRefusal;
  const composerDisabled = loadingModel
    ? `Loading ${loadingModel}… sending resumes when it is in.`
    : (disabledReason ??
      (blindTo ? "This chat has images the loaded model cannot read" : null));
  useDraft(conversationId);
  useLinkedText();
  const [system, setSystem] = useChatSystem(conversationId);
  useLayoutEffect(() => {
    systemRef.current = system;
  }, [system, systemRef]);
  const [editSystem, setEditSystem] = useState(false);
  const [modelMenu, setModelMenu] = useState(false);
  useEffect(() => onChatCommand((command) => command === "models" && setModelMenu(true)), []);
  const navigate = useNavigate();
  const images = useSyncExternalStore(onImageServerChange, imageServer);
  const offer = useExpertsOffer(serving.modelId);
  const experts = useExpertsPanel(offer);
  const [imageMode, setImageMode] = useState<ImageRequest | null>(null);
  useModelTitle(transcript.current, serving.modelId, serving.gears);
  const title = transcript.current ? conversationLabel(transcript.current) : null;
  useEffect(() => {
    document.title = title ? `${title} - Frink Studio` : "Frink Studio";
    return () => {
      document.title = "Frink Studio";
    };
  }, [title]);
  const aui = useAui();
  const count = useAuiState((s) => s.thread.messages.length);
  // Said until the chat goes on.
  const [refused, setRefused] = useState<{ why: string; at: number } | null>(null);
  const compact = () => {
    const { messages, isRunning } = aui.thread.getState();
    const why = composerDisabled
      ? composerDisabled
      : isRunning
        ? "The chat can be summarised when the answer is done."
        : cutForSummary(toTurns(messages))
          ? null
          : "There is nothing to summarise yet.";
    setRefused(why ? { why, at: messages.length } : null);
    if (!why) aui.thread.startRun({ parentId: messages.at(-1)!.id, runConfig: summaryRun });
    return !why;
  };
  const compactIfFull = () =>
    prefs().autoCompact &&
    nearlyFull(contextTokens(aui.thread.getState().messages), serving.context) &&
    compact();

  return (
    <ModelsContext value={models}>
    <TurnContext value={transcript.turns}>
    <div className="flex h-full min-h-0">
    <div className="relative flex min-w-0 flex-1 flex-col">
      <ExpertsButton offer={offer} open={experts.open} onOpen={() => experts.setOpen(true)} />
      <ChatSystemDialog
        open={editSystem}
        onOpenChange={setEditSystem}
        value={system ?? ""}
        fallback={sampling.system}
        onSave={setSystem}
      />
      {stall ||
      transport ||
      serving.synthetic ||
      disabledReason ||
      blindTo ||
      transcript.stale ||
      transcript.error ? (
        <div className="mx-auto w-full max-w-3xl shrink-0 space-y-2 px-4 pt-3">
          {transcript.stale ? (
            <Notice>
              <span className="flex flex-wrap items-center gap-x-2 gap-y-1">
                <span>
                  You were away for {describeAway(transcript.stale.awayMs)}, so
                  this is a new chat. Anything idle for over{" "}
                  {Math.round(RESUME_WINDOW_MS / 60_000)} minutes is not picked
                  back up on its own.
                </span>
                <Button
                  variant="default"
                  size="sm"
                  onClick={transcript.resumeStale}
                >
                  <History />
                  <span className="max-w-[14rem] truncate">
                    Reopen {transcript.stale.label}
                  </span>
                </Button>
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={transcript.dismissStale}
                >
                  Dismiss
                </Button>
              </span>
            </Notice>
          ) : null}
          {transcript.error ? (
            <Notice tone="err">
              This conversation is not being saved: {transcript.error} The
              messages on screen are unaffected, and the next change retries.
            </Notice>
          ) : null}
          {disabledReason ? (
            <Notice tone="warn">
              {disabledReason}{" "}
              <Link to="/ui/models?view=explore" className="underline underline-offset-2">
                Or find one to download
              </Link>
            </Notice>
          ) : null}
          {blindTo ? (
            <Notice tone="warn">This chat has images in it. {blindTo}</Notice>
          ) : null}
          {serving.synthetic ? (
            <Notice tone="err">
              <code className="font-mono">{serving.label}</code> is running on
              synthetic random weights — the output is noise, not a bad model.
            </Notice>
          ) : null}
          {stall ? <Notice tone="warn">{stall}</Notice> : null}
          {transport ? <Notice>{transport}</Notice> : null}
        </div>
      ) : null}

      <div className="min-h-0 flex-1">
        <Thread
          composer={{
            disabledReason: composerDisabled,
            imageRefusal,
            imageServerSet: !!images.base,
            error: fileError ?? (refused?.at === count ? refused.why : null),
            conversationId,
            imageMode: images.base ? imageMode : null,
            onImageMode: setImageMode,
            onAnswer: compactIfFull,
            samplingChanged: changedSampling(sampling),
            controls: (
              <>
                <ContextGauge size={serving.context} onCompact={compact} />
                <ModelSwitcher
                  active={serving.label}
                  open={modelMenu}
                  onOpenChange={setModelMenu}
                  images={images}
                  imageOn={!!imageMode}
                  onImage={(on) => setImageMode(on ? (imageMode ?? lastImageRequest()) : null)}
                />
                {/* It says nothing to the image server. */}
                {serving.modelId && !imageMode ? (
                  <ThinkControl
                    levels={serving.gears ? thinkLevels(serving.gears) : null}
                    current={level}
                    onChange={setLevel}
                  />
                ) : null}
              </>
            ),
            onCommand: (name) =>
              ({
                compact,
                model: () => setModelMenu(true),
                new: transcript.newChat,
                settings: () => navigate("#settings"),
                system: () => setEditSystem(true),
              })[name](),
          }}
          note={
            system ? <ChatSystemNote text={system} onEdit={() => setEditSystem(true)} /> : null
          }
          // Said only where the chat is not kept where one expects it.
          footer={
            transcript.mode === "local" ? (
              <p className="text-center text-2xs text-faint">
                {transcript.reason ?? "Transcript is stored in this browser only."}
              </p>
            ) : null
          }
        />
      </div>
    </div>
    {experts.open ? (
      <ExpertsPanel
        beside={experts.beside}
        modelId={serving.modelId}
        onClose={() => experts.setOpen(false)}
      />
    ) : null}
    </div>
    </TurnContext>
    </ModelsContext>
  );
}

export function ChatScreen() {
  const health = useOutletContext<HealthState>();
  const navigate = useNavigate();
  // `/ui/chat` is a new chat and `/ui/chat/<id>` is that conversation.
  // The URL is the only place that says which one is open, so the
  // address bar cannot disagree with the screen — see `lib/entry-state`.
  const { conversationId } = useParams();
  const saved = useSyncExternalStore(onSamplingChange, storedSampling);
  const [serving, refreshServing] = useServingModel(
    health?.health?.model?.id ?? null,
  );
  // Settled while rendering, so no message can go out in between with the
  // last model's settings.
  const sampling = settingsFor(saved, serving.modelId, DEFAULT_SAMPLING);
  useEffect(() => {
    if (sampling !== saved) setSampling(sampling);
  }, [sampling, saved]);
  const [stall, setStall] = useState<string | null>(null);
  const [transport, setTransport] = useState<string | null>(null);
  const [fileError, setFileError] = useState<string | null>(null);

  const [think, setThinkState] = useState<Record<string, string>>(loadThink);
  const level = currentLevel(serving.gears, serving.modelId ? think[serving.modelId] : null);

  const samplingRef = useLatest(sampling);
  const systemRef = useRef<string | null>(null);
  const servingRef = useLatest(serving);
  const levelRef = useLatest(level);

  const setLevel = useCallback(
    (next: string) => {
      const { modelId } = servingRef.current;
      if (!modelId) return;
      setThinkState((saved) => {
        const updated = rememberLevel(saved, modelId, next);
        saveThink(updated);
        return updated;
      });
    },
    [servingRef],
  );

  const runtime = useFrinkRuntime({
    modelId: () => servingRef.current.modelId,
    modelLabel: () => servingRef.current.label,
    context: () => servingRef.current.context,
    system: () => systemRef.current,
    sampling: () => samplingRef.current,
    imageRefusal: () => imageRefusalOf(servingRef.current),
    onFileError: setFileError,
    think: () => levelRef.current?.wire ?? {},
    thinks: () => !!servingRef.current.gears,
    // A stream that has gone quiet is not the same as a slow model — the
    // server sends a keep-alive comment every 15 s, so silence on the
    // wire means the connection, not the decode. Said out loud rather
    // than left as a spinner that never resolves; `null` means it
    // recovered, and the banner comes down.
    onStall: (ms) =>
      setStall(
        ms === null
          ? null
          : `No data for ${Math.round(ms / 1000)}s. The generation may still be running — ` +
              "a proxy between you and the server may be buffering text/event-stream. " +
              "Stop cancels it on the server, not just here.",
      ),
    // Recovery is visible rather than silent. The answer is the same
    // one either way — the server kept generating into its replay
    // buffer — but "this is a reconnect" and "this is still the
    // original connection" are different facts about what just
    // happened, and only one of them explains a pause.
    onTransport: (mode) =>
      setTransport(
        mode === "stream"
          ? null
          : mode === "resumed"
            ? "The connection dropped. Reconnected and resumed from the last event received — no tokens repeated, none lost."
            : "Streaming is not getting through, so the rest of this answer is being polled from the server's replay buffer. The generation itself was never interrupted.",
      ),
  });

  // A push moves you somewhere you asked to go; a replace corrects an
  // address that was never a place. Opening a conversation and starting
  // a new chat are the first kind, so Back undoes them. The URL a
  // just-created conversation gets, and the URL a declined entry is put
  // back to, are the second.
  const onRoute = useCallback(
    (id: string | null, opts?: { replace?: boolean }) => {
      // A chat not gone back into after a while keeps its tab.
      if (!id && opts?.replace && hasTabs()) openTab(NEW_CHAT);
      navigate(chatPath(id), { replace: opts?.replace ?? false });
    },
    [navigate],
  );

  // Above the provider on purpose: the sync loop needs the runtime
  // object itself (export/import/subscribe), not the React context a
  // component under the provider would read.
  const transcript = useTranscript(runtime, {
    model: () => servingRef.current.modelId,
    routeId: conversationId ?? null,
    onRoute,
  });

  // Coming back to a tab that has been away long enough drops to a new
  // chat — but never over the top of work in progress. A running
  // generation or a half-typed message means the tab was left mid-task,
  // and "you were away" is not a reason to throw that out.
  const transcriptRef = useLatest(transcript);
  useTabActivity(
    useCallback(
      (awayMs: number) => {
        if (runtime.thread.getState().isRunning) return;
        if (!runtime.thread.composer.getState().isEmpty) return;
        transcriptRef.current.onReturnedAfterAway(awayMs);
      },
      [runtime, transcriptRef],
    ),
  );

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <ChatInner
        sampling={sampling}
        level={level}
        setLevel={setLevel}
        serving={serving}
        refreshServing={refreshServing}
        systemRef={systemRef}
        stall={stall}
        transport={transport}
        transcript={transcript}
        fileError={fileError}
        conversationId={conversationId ?? null}
      />
    </AssistantRuntimeProvider>
  );
}
