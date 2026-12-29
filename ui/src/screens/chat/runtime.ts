// The bridge between assistant-ui's thread runtime and frink's public
// `/v1/chat/completions`.
//
// assistant-ui owns the transcript, the composer, autoscroll, branching
// and the abort signal. This file owns exactly one thing: turning a run
// into an SSE request and turning the server's answer back into message
// parts. Every speed the UI prints comes from the server's own `usage`
// block, carried on the message as `metadata.custom.stats`. The one
// clock this file holds is the thought's (`lib/thought.ts`): how long
// the model reasoned before it began to answer is the gap between two
// deltas of the stream, which `usage` does not measure and only the
// stream's consumer can.

import { LIVE_KEY, type Live } from "@/lib/live-answer";
import { addCallDeltas, callId, readSteps, STEPS_KEY, stepsToWire, type ToolStep } from "@/lib/tools";
import { MOST_ROUNDS, offeredTools, runCall } from "@/screens/chat/tool-runs";
import { useState } from "react";
import {
  useLocalRuntime,
  type ChatModelAdapter,
  type ChatModelRunOptions,
  type ChatModelRunResult,
  type ThreadMessage,
} from "@assistant-ui/react";
import {
  ApiError,
  cancelGeneration,
  streamChat,
  type ChatMessage,
  type StreamResult,
  type Transport,
  type Usage,
} from "@/lib/api";
import { fmtInt, fmtMs, fmtNum, isNum } from "@/lib/format";
import type { AnswerStats } from "@/lib/answer-stats";
import { attachedTo } from "@/lib/attachments";
import { contextTokens, MODEL_KEY, SYSTEM_KEY } from "@/lib/chat-context";
import { COMPACTED_KEY, cutForSummary, SUMMARY_REQUEST, summaryKeeps, shorten, summaryShare } from "@/lib/compact";
import { SharedRun } from "@/lib/background";
import { historyToWire, type HistoryTurn } from "@/lib/history-wire";
import { generateImage, imageRequestIn, imageServer, type ImageRequest } from "@/lib/image-server";
import { customFields, prefs } from "@/lib/prefs";
import type { Extra } from "@/lib/samplers";
import { samplingToWire } from "@/lib/sampling-wire";
import { THOUGHT_KEY, type Thought } from "@/lib/thought";
import type { ThinkWire } from "@/lib/think-gears";
import { useLatest } from "@/lib/use-latest";
import { nameRun, show, type Run } from "@/screens/chat/runs";
import { attachmentAdapter, readImage } from "@/screens/chat/read-file";

/** Not re-exported by the react package under its own name. */
type RunConfig = ChatModelRunOptions["runConfig"];

export type Sampling = {
  /** The model these were chosen for (`settingsFor`). */
  model: string | null;
  system: string;
  temperature: number;
  topP: number;
  topK: number;
  minP: number;
  /**
   * `null` sends no `max_tokens` at all, and the server then bounds the
   * answer by the context window alone -- llama.cpp's `n_predict: -1`,
   * and what its own web UI defaults to.
   *
   * This used to be 512. That is a decode-era number: a reasoning model
   * spends more than that THINKING on an ordinary question, the budget
   * runs out inside the thought, and the server correctly returns
   * `finish_reason: "length"` with no answer at all. OpenAI's semantics
   * count reasoning inside the completion budget, so the accounting was
   * right and the number was wrong. There is no number that is right
   * for every model, which is why the default is now no number: the
   * context is the only limit that is always true.
   */
  maxTokens: number | null;
  /**
   * llama.cpp's `reasoning_budget_tokens`: how many tokens the model
   * may think for before the server forces the closing tag and the
   * answer begins. `null` sends nothing and the server's own default
   * applies (unrestricted unless it was started with
   * `--reasoning-budget`). Unlike `max_tokens`, this never cuts the
   * answer: it moves the model out of its thought and into one.
   */
  reasoningBudget: number | null;
  /** The samplers beyond these, under their wire names. */
  extra: Extra;
  /** The order the samplers run in; empty is the server's. */
  samplers: string;
};

export const DEFAULT_SAMPLING: Sampling = {
  model: null,
  system: "",
  temperature: 0.7,
  topP: 0.95,
  topK: 40,
  minP: 0.05,
  maxTokens: null,
  reasoningBudget: null,
  extra: {},
  samplers: "",
};

/** The `max_tokens` the previous default sent. A saved settings blob
 * still carrying it was never a choice, so it is not kept. */
export const LEGACY_MAX_TOKENS = 512;

/** Whether an answer with this outcome can be picked up where it stopped. */
export function canContinue(outcome: AnswerStats["outcome"]): boolean {
  return (
    outcome === "length" ||
    outcome === "stopped-by-you" ||
    outcome === "stopped-by-server"
  );
}

/**
 * A partial turn to carry on from: what the cut-off message already
 * holds, so the continuation starts from it rather than from nothing.
 *
 * `thoughtMs` is how long the first attempt thought. A continuation
 * that resumes inside the thought adds to it rather than restarting
 * the clock, so the summary at the end counts the whole thought and
 * not the second half of it.
 */
export type ContinueFrom = {
  reasoning: string;
  text: string;
  thoughtMs?: number;
  /** The tool calls made before it. */
  steps?: ToolStep[];
};

const CONTINUE_KEY = "continueFrom";

/**
 * The run config that turns a reload into a continuation.
 *
 * The parts ride in `runConfig.custom` because that is the one channel
 * assistant-ui carries from the button that starts a run to the adapter
 * that serves it. Written here and read by `readContinuation` below, so
 * the key is spelled once.
 */
export function continuationRun(from: ContinueFrom): RunConfig {
  return { custom: { [CONTINUE_KEY]: from } };
}

function readContinuation(runConfig: RunConfig): ContinueFrom | null {
  const value = runConfig.custom?.[CONTINUE_KEY] as Partial<ContinueFrom> | undefined;
  if (!value || typeof value !== "object") return null;
  return {
    reasoning: typeof value.reasoning === "string" ? value.reasoning : "",
    text: typeof value.text === "string" ? value.text : "",
    ...(isNum(value.thoughtMs) ? { thoughtMs: value.thoughtMs } : {}),
    steps: readSteps({ [STEPS_KEY]: value.steps }),
  };
}

/** The run config that asks for a summary instead of an answer. */
export const summaryRun: RunConfig = { custom: { summarise: true } };

/** The reasoning and text parts of a message, concatenated by kind. */
export function partsText(
  content: readonly { type: string; text?: string }[],
): ContinueFrom {
  const pick = (kind: string) =>
    content
      .filter((part) => part.type === kind && typeof part.text === "string")
      .map((part) => part.text as string)
      .join("");
  return { reasoning: pick("reasoning"), text: pick("text") };
}

/** Turns the server's `usage` into one line, omitting anything absent. */
export function statLine(usage: Usage | null | undefined): string {
  const parts: string[] = [];
  if (isNum(usage?.time_to_first_token_ms))
    parts.push(`TTFT ${fmtMs(usage.time_to_first_token_ms)}`);
  if (usage) {
    const prefill = [`${fmtInt(usage.prompt_tokens)} tok`];
    if (isNum(usage.prompt_per_second))
      prefill.push(`${fmtNum(usage.prompt_per_second)} tok/s`);
    if (isNum(usage.prompt_eval_duration_ms))
      prefill.push(fmtMs(usage.prompt_eval_duration_ms));
    parts.push(`prefill ${prefill.join(" · ")}`);

    const decode = [`${fmtInt(usage.completion_tokens)} tok`];
    if (isNum(usage.predicted_per_second))
      decode.push(`${fmtNum(usage.predicted_per_second)} tok/s`);
    if (isNum(usage.generation_duration_ms))
      decode.push(fmtMs(usage.generation_duration_ms));
    parts.push(`decode ${decode.join(" · ")}`);

    if (isNum(usage.cached_tokens))
      parts.push(`cached ${fmtInt(usage.cached_tokens)} tok`);
  }
  return parts.join("  ·  ");
}

/** Flattens assistant-ui's messages into the turns `historyToWire` reads. */
export function toTurns(messages: readonly ThreadMessage[]): HistoryTurn[] {
  return messages.map((message) => ({
    role: message.role,
    text: partsText(message.content).text,
    ...(prefs().sendThoughts ? { thought: partsText(message.content).reasoning } : {}),
    steps: readSteps(message.metadata.custom),
    summaryKeeps: summaryKeeps(message.metadata.custom),
    // Half a summary would lose the other half of the chat.
    failed:
      message.status?.type === "incomplete" &&
      (message.status.reason === "error" || summaryKeeps(message.metadata.custom) !== undefined),
    files: message.role === "user" ? attachedTo(message) : [],
    imageRequest: !!imageRequestIn(message.metadata.custom),
  }));
}

/**
 * A run answered by the image server instead of the model.
 *
 * The picture is redrawn through `readImage`, so what is saved with the
 * chat is a file of a size the conversation store will take.
 */
async function* drawImage(
  prompt: string,
  request: ImageRequest,
  signal: AbortSignal,
): AsyncGenerator<ChatModelRunResult, void> {
  const server = imageServer();
  if (!server.base)
    throw new Error("No image server is set. Add one on the Connect screen.");
  yield { content: [], metadata: { custom: { [DRAWING_KEY]: true } } };
  try {
    const drawn = await generateImage(server, prompt, request, signal);
    const image = await readImage(await (await fetch(drawn)).blob(), "The image");
    yield {
      content: [{ type: "image", image, filename: imageName(prompt) }],
      status: { type: "complete", reason: "stop" },
      metadata: { custom: {} },
    };
  } catch (cause) {
    if (!signal.aborted) throw cause;
  }
}

/** On an assistant turn while the image server works on it, and after a
 * stop, which is what says an image was on its way. */
export const DRAWING_KEY = "drawing";

function imageName(prompt: string): string {
  return prompt.replace(/[^\p{L}\p{N}]+/gu, " ").trim().slice(0, 48) || "image";
}

/** A callback stream turned into something `for await` can drain. */
function pump<T>() {
  const queue: T[] = [];
  let wake: (() => void) | null = null;
  let ended = false;
  return {
    push(value: T) {
      queue.push(value);
      wake?.();
      wake = null;
    },
    end() {
      ended = true;
      wake?.();
      wake = null;
    },
    async *drain(): AsyncGenerator<T, void> {
      for (;;) {
        while (queue.length) yield queue.shift()!;
        if (ended) return;
        await new Promise<void>((resolve) => {
          wake = resolve;
        });
      }
    },
  };
}

export type ChatDeps = {
  /** The model id `/v1/models` reports right now. */
  modelId: () => string | null;
  /** What the person is shown for it. */
  modelLabel: () => string | null;
  /** Tokens the served model has room for. */
  context: () => number | null;
  /** The chat's own system prompt; `null` is none. */
  system: () => string | null;
  sampling: () => Sampling;
  /**
   * The think level's request fields for the model serving right now:
   * empty unless the user picked a gear other than the server's
   * default (`lib/think-gears.ts`).
   */
  think: () => ThinkWire;
  /** Whether the model may think before it answers. */
  thinks: () => boolean;
  /** Why the served model cannot be shown an image, or null. */
  imageRefusal: () => string | null;
  /** A file could not be added, and why; `null` once that is past. */
  onFileError: (message: string | null) => void;
  /** `ms` when the stream has gone quiet, `null` when it came back. */
  onStall: (ms: number | null) => void;
  /**
   * How the answer is arriving right now: live, over a reconnect, or
   * over the polling fallback. Reported rather than hidden — a
   * reconnect that silently replaces the original connection leaves the
   * user watching an indicator that has stopped meaning anything.
   */
  onTransport: (transport: Transport) => void;
};

type RunDeps = Omit<ChatDeps, "imageRefusal" | "onFileError">;
type Asked = Pick<ChatModelRunOptions, "messages" | "abortSignal" | "runConfig">;

/** The answer is made apart from the thread that shows it, so that it can
 * outlive it (`lib/background.ts`). */
function makeAdapter(deps: RunDeps): ChatModelAdapter {
  const { answer } = answers(deps);
  return {
    async *run({ messages, abortSignal, runConfig }) {
      yield* show(
        new SharedRun((signal, run) => answer({ messages, abortSignal: signal, runConfig }, run)),
        abortSignal,
      );
    },
  };
}

function answers(deps: RunDeps) {
  return {
    async *answer(
      { messages, abortSignal, runConfig }: Asked,
      run: Run,
    ): AsyncGenerator<ChatModelRunResult, void> {
      const asked = messages.filter((message) => message.role === "user").at(-1);
      const request = imageRequestIn(asked?.metadata.custom);
      const cut = runConfig.custom?.summarise ? cutForSummary(toTurns(messages)) : null;
      if (asked && request && !cut) {
        yield* drawImage(partsText(asked.content).text, request, abortSignal);
        return;
      }

      const sampling = deps.sampling();
      const wire: ChatMessage[] = [];
      const ownSystem = deps.system();
      const system = (ownSystem || sampling.system).trim();
      if (system) wire.push({ role: "system", content: system });
      const whole = historyToWire(toTurns(messages));
      if (cut) {
        const older = historyToWire(cut.older);
        wire.push(...shorten(older, summaryShare(older, whole, contextTokens(messages), deps.context())));
        wire.push({ role: "user", content: prefs().summaryPrompt.trim() || SUMMARY_REQUEST });
        // Marked before the first token, so it never looks like an answer.
        yield { content: [], metadata: { custom: { [COMPACTED_KEY]: cut.keeps } } };
      } else {
        wire.push(...whole);
      }

      // A continuation: the cut-off turn goes back as the trailing
      // assistant message, thought and all, and the server is asked to
      // keep writing it rather than to open a new one. The new message
      // starts out holding what the old one had, so the stream appends
      // to a visible answer rather than replaying it.
      const resume = readContinuation(runConfig);
      // Each round of tool calls, the finished ones of a continued answer
      // first. A new list per change: the reader holds on to the old one.
      let steps: ToolStep[] = resume?.steps ?? [];
      wire.push(...stepsToWire(steps, true));
      const tools = cut ? [] : offeredTools();
      // Stopped between two rounds, there is no turn to write on.
      let going = resume?.text || resume?.reasoning || !steps.length ? resume : null;
      if (going) {
        wire.push({
          role: "assistant",
          content: going.text,
          ...(going.reasoning ? { reasoning_content: going.reasoning } : {}),
        });
      }

      const model = deps.modelLabel();
      for (;;) {
        // ONE pump, carrying tagged chunks, rather than one per kind.
        // Two queues drained in sequence would be two structures that
        // have to agree about ordering, and they would disagree the first
        // time a model interleaved thinking with its answer.
        const tokens = pump<{ kind: "text" | "reasoning"; text: string } | { kind: "live"; live: Live }>();
        let calls: { name: string; args: string }[] = [];
        let requestId: string | null = null;
        let result: StreamResult | null = null;
        let failure: unknown = null;

        // Both cancellation tiers, because one is not enough. assistant-ui
        // aborts the fetch, which closes the socket — and the server now
        // notices that. But a proxy can hold the backend connection open,
        // so the explicit `POST /v1/cancel` goes out too. Both end at the
        // same server-side flag, so doing both is never worse than either.
        const onAbort = () => cancelGeneration(requestId);
        abortSignal.addEventListener("abort", onAbort, { once: true });

        const task = streamChat(
          {
            model: deps.modelId() || "frink",
            messages: wire,
            // A limit meant for answers would cut the summary short.
            ...samplingToWire(cut ? { ...sampling, maxTokens: null } : sampling),
            ...deps.think(),
            ...(deps.thinks() ? { reasoning_control: true } : {}),
            return_progress: true,
            timings_per_token: true,
            ...customFields(prefs().customJson).fields,
            ...(tools.length
              ? {
                  tools: tools.map((t) => t.definition),
                  ...(steps.length >= MOST_ROUNDS ? { tool_choice: "none" as const } : {}),
                }
              : {}),
            ...(going ? { continue_final_message: true } : {}),
          },
          {
            signal: abortSignal,
            onRequestId: (id) => {
              // Named on the first chunk, which is what makes an explicit
              // cancel possible at all — there is nothing to cancel by
              // before the server has said what this generation is called.
              requestId = id;
              nameRun(run, id);
              live.add(id);
            },
            onCalls: (deltas) => (calls = addCallDeltas(calls, deltas)),
            onProgress: (prompt) => tokens.push({ kind: "live", live: { prompt } }),
            onRate: (rate) => tokens.push({ kind: "live", live: { rate } }),
            onToken: (token) => tokens.push({ kind: "text", text: token }),
            onReasoning: (token) =>
              tokens.push({ kind: "reasoning", text: token }),
            // Said over the chat on screen, which may be another one.
            onStall: (ms) => run.watched && deps.onStall(ms),
            onTransport: (transport) => run.watched && deps.onTransport(transport),
          },
        )
          .then((r) => {
            result = r;
          })
          .catch((error) => {
            failure = error;
          })
          .finally(() => {
            if (requestId) live.delete(requestId);
            tokens.end();
          });

        let text = going?.text ?? "";
        let reasoning = going?.reasoning ?? "";
        let now: Live = {};
        // Thinking is shown ABOVE the answer, which is also the order it
        // arrives in. An empty part is never emitted: a model that does
        // not think must not grow an empty block, and an answer that has
        // not started must not be an empty bubble under one.
        const parts = () => [
          ...(reasoning ? [{ type: "reasoning" as const, text: reasoning }] : []),
          ...(text ? [{ type: "text" as const, text }] : []),
        ];

        // The thought clock. It starts on the first reasoning delta and
        // stops on the first content delta, or on the end of the stream
        // when no answer ever came (cut off inside the thought, or
        // stopped). A continuation inherits the earlier attempt's time
        // and, if it is still thinking, resumes the clock BEHIND `now` by
        // that much, so one running total covers both halves.
        let thought: Thought | undefined = isNum(going?.thoughtMs)
          ? { state: "done", ms: going.thoughtMs }
          : undefined;
        const thoughtStarts = () => {
          if (thought?.state === "thinking") return;
          const before = thought?.ms ?? 0;
          thought = { state: "thinking", startedAt: Date.now() - before };
        };
        const thoughtEnds = () => {
          if (thought?.state !== "thinking") return;
          thought = { state: "done", ms: Math.max(0, Date.now() - thought.startedAt) };
        };
        // Every yield carries the whole `custom` block: assistant-ui
        // replaces it per yield rather than merging key by key, so a
        // yield that named only `stats` would drop the thought.
        const custom = (rest: Record<string, unknown> = {}) => ({
          ...(thought ? { [THOUGHT_KEY]: thought } : {}),
          ...(model ? { [MODEL_KEY]: model } : {}),
          ...(ownSystem !== null ? { [SYSTEM_KEY]: ownSystem } : {}),
          ...(cut ? { [COMPACTED_KEY]: cut.keeps } : {}),
          ...(steps.length ? { [STEPS_KEY]: steps } : {}),
          ...rest,
        });

        try {
          for await (const chunk of tokens.drain()) {
            if (chunk.kind === "live") {
              now = chunk.live;
              // A speed comes with a token, whose update shows it.
              if (now.rate) continue;
            } else if (chunk.kind === "reasoning") {
              reasoning += chunk.text;
              thoughtStarts();
            } else {
              text += chunk.text;
              thoughtEnds();
            }
            yield { content: parts(), metadata: { custom: custom({ [LIVE_KEY]: now }) } };
          }
          await task;
        } finally {
          thoughtEnds();
          abortSignal.removeEventListener("abort", onAbort);
        }

        const finished = result as StreamResult | null;
        const error = failure;

        if (!error && calls.length && finished?.finishReason === "tool_calls") {
          // The unfinished turn that was continued is this one now.
          if (going) wire.pop();
          going = null;
          const before = steps;
          const step: ToolStep = {
            thought: reasoning,
            text,
            calls: calls.map((c) => ({ ...c, id: callId(), state: "waiting" })),
          };
          text = "";
          reasoning = "";
          thought = undefined;
          for (const [at, call] of step.calls.entries()) {
            // One after another: the next may build on what this one did.
            for await (const update of runCall(call, tools, abortSignal)) {
              step.calls = step.calls.map((c, i) => (i === at ? update : c));
              steps = [...before, { ...step }];
              yield { content: [], metadata: { custom: custom() } };
            }
            if (abortSignal.aborted) return;
          }
          wire.push(...stepsToWire([step], true));
          continue;
        }

        if (!error) {
          const id = finished?.requestId || requestId;
          // The server won the race: it noticed the cancel and closed the
          // stream cleanly, so this arrives as a finished response rather
          // than as an AbortError. Saying so is the difference between a
          // short answer and a truncated one, which look identical.
          const cancelled = finished?.finishReason === "cancelled";
          // `length` is the server saying the budget ran out, not the
          // model saying it was done. For a reasoning model that most
          // often happens INSIDE the thought, so the message has thinking
          // and no answer -- which, marked complete, looked like a model
          // that chose to say nothing.
          const cutOff = finished?.finishReason === "length";
          const stats: AnswerStats = {
            line: statLine(finished?.usage),
            requestId: id,
            outcome: cancelled ? "stopped-by-server" : cutOff ? "length" : "ok",
            usage: finished?.usage ?? null,
          };
          yield {
            // The reasoning is kept on the finished message too. Dropping
            // it here would make the thinking vanish at the moment the
            // answer completes, which reads as a rendering bug.
            content: parts(),
            status: cancelled
              ? { type: "incomplete", reason: "cancelled" }
              : cutOff
                ? { type: "incomplete", reason: "length" }
                : { type: "complete", reason: "stop" },
            metadata: { custom: custom({ stats }) },
          } satisfies ChatModelRunResult;
          return;
        }

        // Stopped, not failed: the tokens that did arrive are kept, and
        // `statsOf` reads the rest from the message's status.
        if (error instanceof Error && error.name === "AbortError") return;

        const message =
          error instanceof ApiError && error.isAuth
            ? `${error.message}\n\nThis server requires an API key. Set it on the Connect screen.`
            : error instanceof Error
              ? error.message
              : String(error);
        throw new Error(message);
      }
    },
  };
}

/**
 * Ids of generations that are on the wire right now.
 *
 * The tab closing mid-answer is precisely the case an AbortSignal
 * cannot cover: the page is gone before the abort is delivered. A
 * `keepalive` POST is the one request that survives it.
 */
const live = new Set<string>();

if (typeof window !== "undefined") {
  window.addEventListener("pagehide", () => {
    for (const id of live) cancelGeneration(id);
  });
}

export function useFrinkRuntime(deps: ChatDeps) {
  // The adapter is built once and reads its inputs through a latest-value
  // box, so a sampling change mid-conversation applies to the next send
  // without tearing down the runtime (which would drop the transcript).
  const ref = useLatest(deps);

  // Read through the box, never captured: each arrow is called at send
  // time, so the adapter always sees the settings as they are then.
  // eslint-disable-next-line react-hooks/refs -- see lib/use-latest.ts
  const [adapter] = useState(() =>
    makeAdapter({
      modelId: () => ref.current.modelId(),
      modelLabel: () => ref.current.modelLabel(),
      context: () => ref.current.context(),
      system: () => ref.current.system(),
      sampling: () => ref.current.sampling(),
      think: () => ref.current.think(),
      thinks: () => ref.current.thinks(),
      onStall: (ms) => ref.current.onStall(ms),
      onTransport: (transport) => ref.current.onTransport(transport),
    }),
  );

  // eslint-disable-next-line react-hooks/refs -- as above
  const [attachments] = useState(() =>
    attachmentAdapter({
      imageRefusal: () => ref.current.imageRefusal(),
      onError: (message) => ref.current.onFileError(message),
    }),
  );

  return useLocalRuntime(adapter, { adapters: { attachments } });
}
