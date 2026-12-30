// The secret of the server's agent sessions, which its link brings along as
// `#agents=<secret>`. Whoever has it can run programs as the user, so it is
// out of the address before anything else is done, and is kept in this tab
// alone: never in localStorage, a URL, a file or a message.

const KEY = "frink.studio.agents";
const IN_ADDRESS = /^#agents=(.*)$/s;
/** Anything else would not be one, and could not be sent as a header. */
const SECRET = /^[0-9a-f]{16,256}$/i;

let kept: string | null = null;

/** Whether another page shows this one inside itself. It could lay
 * something over it, so there are no sessions here then, and no secret. */
export function isFramed(): boolean {
  return window.top !== window.self;
}

export function agentSecret(): string | null {
  if (isFramed()) return null;
  if (kept) return kept;
  try {
    const stored = sessionStorage.getItem(KEY) ?? "";
    kept = SECRET.test(stored) ? stored : null;
  } catch {
    /* storage is off: it lasts until the page is reloaded */
  }
  return kept;
}

/** One the server refused is of no use to anyone. */
export function forgetAgentSecret(): void {
  kept = null;
  try {
    sessionStorage.removeItem(KEY);
  } catch {
    /* it was not stored either */
  }
}

/** Takes the secret out of the address. `true` when there is a new one. */
export function takeAgentSecret(): boolean {
  const { hash, pathname, search } = window.location;
  const found = IN_ADDRESS.exec(hash);
  if (!found) return false;
  window.history.replaceState(window.history.state, "", pathname + search);
  if (isFramed() || !SECRET.test(found[1])) return false;
  kept = found[1];
  try {
    sessionStorage.setItem(KEY, kept);
  } catch {
    /* as above */
  }
  return true;
}

/** Whether `origin` is on this computer: the server is, and nothing else is
 * to be sent the secret. */
export function isThisComputer(origin: string): boolean {
  if (!URL.canParse(origin)) return false;
  const { protocol, hostname } = new URL(origin);
  if (protocol !== "http:" && protocol !== "https:") return false;
  return hostname === "localhost" || hostname === "[::1]" || /^127(\.\d+){3}$/.test(hostname);
}
