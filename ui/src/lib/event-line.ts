// A stream of server-sent events that is read for as long as it speaks.

export type Open = (path: string, signal: AbortSignal) => Promise<ReadableStream<Uint8Array>>;

/** The server says something every 15 s. A proxy can keep a line open whose
 * other end is gone, so a longer silence is a lost connection. */
const SILENCE_MS = 40_000;

/** Splits a text of server-sent events that arrives in pieces. */
export function eventReader<E>(onEvent: (event: E) => void): (text: string) => void {
  let buffer = "";
  return (text) => {
    buffer += text;
    for (let end = buffer.indexOf("\n\n"); end !== -1; end = buffer.indexOf("\n\n")) {
      const frame = buffer.slice(0, end);
      buffer = buffer.slice(end + 2);
      for (const line of frame.split("\n"))
        if (line.startsWith("data:")) onEvent(JSON.parse(line.slice(5)) as E);
    }
  };
}

/** Reads `path` until it ends, falls silent or `signal` is aborted. Rejects
 * when it is refused or breaks. `onHeard` is called with every sign of life. */
export async function readEvents<E>(
  open: Open,
  path: string,
  signal: AbortSignal,
  onEvent: (event: E) => void,
  onHeard: () => void = () => {},
): Promise<"ended" | "silent"> {
  const line = new AbortController();
  const hangUp = () => line.abort();
  signal.addEventListener("abort", hangUp, { once: true });
  let silent = false;
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    const reader = (await open(path, line.signal)).getReader();
    const decoder = new TextDecoder();
    const read = eventReader<E>((event) => {
      if (!line.signal.aborted) onEvent(event);
    });
    for (;;) {
      onHeard();
      clearTimeout(timer);
      timer = setTimeout(() => {
        silent = true;
        hangUp();
      }, SILENCE_MS);
      const { value, done } = await reader.read();
      if (done || line.signal.aborted) return silent ? "silent" : "ended";
      read(decoder.decode(value, { stream: true }));
    }
  } catch (cause) {
    if (silent) return "silent";
    // One that sent what cannot be read is still open.
    hangUp();
    throw cause;
  } finally {
    clearTimeout(timer);
    signal.removeEventListener("abort", hangUp);
  }
}
