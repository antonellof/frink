// What an MCP server read, as files a message can carry. From here on they
// are treated as if the reader had added them: the same kinds, the same sizes.

import { fileKind, MAX_TEXT_BYTES } from "./attachments.ts";
import { fmtBytes } from "./format.ts";
import type { McpContent } from "./mcp.ts";

/** A folder can be one resource. */
export const MOST_FILES = 10;

/** `text` cut to `most` bytes, saying so in its last line. */
export function cutText(text: string, most = MAX_TEXT_BYTES): string {
  const bytes = new TextEncoder().encode(text);
  if (bytes.length <= most) return text;
  const note = `\n[cut: the first ${fmtBytes(most)} of ${fmtBytes(bytes.length)}]`;
  // A character cut in half at the end is left out.
  const kept = new TextDecoder().decode(bytes.subarray(0, most - note.length), { stream: true });
  return kept + note;
}

/** A server's word for something, on one line and of a bearable length. */
export function plainName(name: string): string {
  // eslint-disable-next-line no-control-regex -- they are what is taken out
  const line = name.replace(/[\u0000-\u001f\u007f\u2028\u2029\s]+/g, " ").trim();
  // The end has the extension.
  return line.length > 80 ? `…${line.slice(-79)}` : line;
}

/** The last part of an address, or all of it. */
function lastPart(uri: string): string {
  const part = uri.replace(/[?#].*$/, "").split("/").filter(Boolean).at(-1) ?? uri;
  try {
    return decodeURIComponent(part);
  } catch {
    return part;
  }
}

/** The files in `contents`, each under its server's name. `name` is what the
 * reader picked; more than one file go by their own addresses. */
export function toFiles(contents: readonly McpContent[], server: string, name?: string) {
  const files = contents.slice(0, MOST_FILES).map((one) => {
    const own = name && contents.length === 1 ? name : lastPart(one.uri) || name || "file";
    let title = plainName(`${server}: ${own}`);
    if ("blob" in one) return new File([bytesOf(one.blob, title)], title, { type: one.mimeType });
    let type = one.mimeType || "text/plain";
    const kind = fileKind({ name: title, type });
    // It is text, whatever it is called.
    if (kind !== "text" && kind !== "svg") {
      title += ".txt";
      type = "text/plain";
    }
    return new File([kind === "svg" ? one.text : cutText(one.text)], title, { type });
  });
  const left = contents.length - files.length;
  const size = (one: McpContent) => ("text" in one ? new Blob([one.text]).size : 0);
  const cut = files.filter((file, i) => size(contents[i]) > file.size).map((file) => `${file.name} was cut to ${fmtBytes(MAX_TEXT_BYTES)}.`);
  /** What the reader should know is missing. */
  const note = [...cut, left ? `${left} more ${left === 1 ? "file was" : "files were"} left out.` : ""].filter(Boolean).join(" ");
  return { files, note };
}

function bytesOf(base64: string, name: string) {
  try {
    return Uint8Array.from(atob(base64), (char) => char.charCodeAt(0));
  } catch {
    throw new Error(`${name} did not arrive whole.`);
  }
}
