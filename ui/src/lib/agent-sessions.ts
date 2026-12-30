// The coding agents the server runs: its routes, and what it offers.
//
// The wire is `frink_api::agents`; docs/reference/agent-sessions.md has the
// rules. Each request carries the secret of the link (`agent-secret.ts`).
import { ApiError, baseUrl, getJson, openStream, postJson, routes } from "./api.ts";
import { agentSecret, forgetAgentSecret, isFramed, isThisComputer } from "./agent-secret.ts";

export type AgentState = "starting" | "idle" | "working" | "waiting" | "ended";

export type AgentSession = {
  id: string;
  agent: string;
  folder: string;
  title: string;
  /** Milliseconds since 1970. */
  created: number;
  state: AgentState;
};

export type AgentKind = { id: string; name: string; installed: boolean; install: string };

export type AgentsView = {
  folders: string[];
  agents: AgentKind[];
  /** Newest first. */
  sessions: AgentSession[];
  /** How long a question waits, and how long while no page is on it. */
  answer_within_ms: number;
  page_within_ms: number;
};

/** What the server says to a page that asks for its sessions. */
export type AgentsOffer =
  | { state: "unknown" }
  /** It runs no agents. */
  | { state: "off"; why: string }
  /** It may, and not for this page. */
  | { state: "locked"; why: string }
  | { state: "on"; view: AgentsView; askedAt: number; trouble: string | null };

function extra(): Record<string, string> {
  if (isFramed())
    throw new ApiError(0, "Another page shows Studio inside itself. Open Studio in a tab of its own.", {
      error: { type: "agents_framed" },
    });
  if (!isThisComputer(baseUrl()))
    throw new ApiError(
      0,
      "Agent sessions work only on the computer the server runs on, and this page talks to another one.",
      { error: { type: "agents_elsewhere" } },
    );
  const secret = agentSecret();
  return secret ? { "x-frink-agents": secret } : {};
}

/** Every request goes through here, and a secret that is refused is dropped. */
async function asked<T>(ask: (extra: Record<string, string>) => Promise<T>): Promise<T> {
  const sent = agentSecret();
  try {
    return await ask(extra());
  } catch (cause) {
    // Another link may have come in the meantime.
    if (kindOf(cause) === "agents_secret" && sent && sent === agentSecret()) forgetAgentSecret();
    throw cause;
  }
}

/** The server's name for a refusal. */
export function kindOf(cause: unknown): string | null {
  if (!(cause instanceof ApiError)) return null;
  const type = (cause.body as { error?: { type?: unknown } } | null)?.error?.type;
  return typeof type === "string" ? type : null;
}

/** The server's reason, as a sentence. */
export function sayWhy(cause: unknown): string {
  const why = (cause instanceof Error ? cause.message : String(cause)).trim();
  const sentence = why.charAt(0).toUpperCase() + why.slice(1);
  return /[.!?]$/.test(sentence) ? sentence : `${sentence}.`;
}

export const openEvents = (path: string, signal: AbortSignal) =>
  asked((extra) => openStream(path, signal, extra));

const post = <T>(path: string, body: unknown) => asked((extra) => postJson<T>(path, body, { extra }));

export const startSession = (agent: string, folder: string, text: string) =>
  post<AgentSession>(routes.adminAgents, { agent, folder, text });
export const saySession = (id: string, text: string) =>
  post<AgentSession>(routes.adminAgent(id, "message"), { text });
export const answerAsk = (id: string, ask: string, yes: boolean) =>
  post<AgentSession>(routes.adminAgent(id, "answer"), { ask, yes });
export const stopSession = (id: string) => post<AgentSession>(routes.adminAgent(id, "stop"), {});
export const deleteSession = (id: string) => post<unknown>(routes.adminAgent(id, "delete"), {});

/** What a failed look at the sessions says about the server. `null`: nothing. */
export function offerFrom(cause: unknown): AgentsOffer | null {
  const kind = kindOf(cause);
  if (kind === "agents_off") return { state: "off", why: sayWhy(cause) };
  if (kind?.startsWith("agents_")) return { state: "locked", why: sayWhy(cause) };
  if (!(cause instanceof ApiError)) return null;
  if (cause.status === 401)
    return { state: "locked", why: "The server asks for its API key, which goes on the Connect page." };
  if (cause.isMissingEndpoint)
    return { state: "off", why: "This server is too old to run coding agents." };
  return null;
}

let offer: AgentsOffer = { state: "unknown" };
const listeners = new Set<() => void>();
let looking: Promise<void> | null = null;

function set(next: AgentsOffer) {
  offer = next;
  for (const tell of listeners) tell();
}

/** One for the whole page: the sidebar and the screen say the same. */
export const agentsOffer = {
  get: () => offer,
  subscribe: (listener: () => void) => {
    listeners.add(listener);
    return () => void listeners.delete(listener);
  },
  /** Asks the server, once at a time. */
  look: () =>
    (looking ??= (async () => {
      const askedAt = Date.now();
      try {
        const view = await asked((extra) => getJson<AgentsView>(routes.adminAgents, { extra }));
        set({ state: "on", view, askedAt, trouble: null });
      } catch (cause) {
        const why = sayWhy(cause);
        // What was there a moment ago is still the best there is to show.
        set(offerFrom(cause) ?? (offer.state === "on" ? { ...offer, trouble: why } : { state: "off", why }));
      } finally {
        looking = null;
      }
    })()),
};
