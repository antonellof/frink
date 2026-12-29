// What a message can carry beside its text: images, and text files.
//
// Pure, so node's runner can test it. Turning a dropped file into one of
// these needs a canvas and lives in `screens/chat/read-file.ts`.
//
// An attachment is stored in the message's opaque `metadata`, which the
// conversation store hands back byte-identical. The store's own `content`
// stays the text the person typed, so a transcript is still readable by
// something that is not this app.

/** Where attachments ride in a stored message's `metadata.custom`. */
export const ATTACHMENTS_KEY = "attachments";

/** Marks a user turn that asked the image server, not the model. */
export const IMAGE_REQUEST_KEY = "imageRequest";

export type Attached = {
  kind: "image" | "text";
  name: string;
  /** A `data:image/...` URL, or the file's text. */
  data: string;
};

/**
 * The longest side an image is sent at.
 *
 * Every projector frink runs scales its image down, so a 48-megapixel
 * photo costs upload and storage and buys nothing. A saved conversation
 * holds at most 8 MiB in all.
 */
export const MAX_IMAGE_SIDE = 1536;

/** The largest text file, in bytes. Past this it fills most contexts. */
export const MAX_TEXT_BYTES = 256 * 1024;

/** The most PDF pages sent as images: a stored chat holds 8 MiB in all. */
export const MAX_PDF_PAGES = 10;

/** The pixels of a PDF page, whose size is in points, 72 to the inch. More
 * than 144 to the inch was asked for, so it is not cut to an image's side. */
export const pagePixels = (width: number, height: number, dpi: number) =>
  fitWithin((width * dpi) / 72, (height * dpi) / 72, MAX_IMAGE_SIDE * Math.max(1, dpi / 144));

/** The words of a PDF page, its lines kept. */
export function pageText(items: readonly object[]): string {
  return items
    .map((item) => {
      const { str, hasEOL } = item as { str?: string; hasEOL?: boolean };
      return (str ?? "") + (hasEOL ? "\n" : "");
    })
    .join("")
    .trim();
}

/** The name of a pasted text, when `taken` are already added. */
export function pastedName(taken: readonly string[]): string {
  for (let i = 1; ; i++) {
    const name = i === 1 ? "pasted.txt" : `pasted-${i}.txt`;
    if (!taken.includes(name)) return name;
  }
}

const IMAGE_TYPES = /^image\/(png|jpe?g|webp|gif|bmp|avif|heic|heif)$/i;
const IMAGE_NAMES = /\.(png|jpe?g|webp|gif|bmp|avif|heic|heif)$/i;
const TEXT_NAMES =
  /\.(txt|md|markdown|rst|csv|tsv|json|jsonl|ya?ml|toml|ini|cfg|conf|env|log|xml|html?|css|scss|js|mjs|cjs|jsx|ts|tsx|py|rs|go|c|h|cc|cpp|hpp|cs|java|kt|swift|rb|php|pl|lua|r|jl|sql|sh|bash|zsh|fish|ps1|bat|tex|diff|patch|jinja|proto|graphql|vue|svelte|cu|metal|glsl|wgsl)$/i;
const TEXT_FILES = /^(dockerfile|makefile|readme|license|cargo\.lock|\.gitignore)$/i;

/** A PDF is sent as text or as images, and so is an SVG. */
export type FileKind = Attached["kind"] | "pdf" | "svg";

export function fileKind(file: { name: string; type: string }): FileKind | null {
  if (/svg/i.test(file.type) || /\.svg$/i.test(file.name)) return "svg";
  if (file.type === "application/pdf" || /\.pdf$/i.test(file.name)) return "pdf";
  if (IMAGE_TYPES.test(file.type) || IMAGE_NAMES.test(file.name)) return "image";
  if (TEXT_NAMES.test(file.name) || TEXT_FILES.test(file.name)) return "text";
  if (/^text\//i.test(file.type) || /^application\/(json|xml)$/i.test(file.type)) return "text";
  return null;
}

/** The size an image is drawn at: its own, or scaled to fit. */
export function fitWithin(width: number, height: number, side: number) {
  const scale = Math.min(1, side / Math.max(width, height, 1));
  return {
    width: Math.max(1, Math.round(width * scale)),
    height: Math.max(1, Math.round(height * scale)),
  };
}

/** Only an inline raster image: never a remote URL, never an SVG. */
export function isImageData(value: unknown): value is string {
  return (
    typeof value === "string" &&
    /^data:image\/(png|jpeg|webp|gif);base64,[A-Za-z0-9+/]+=*$/.test(value)
  );
}

/** A text file as the model reads it, in the form llama.cpp's own web UI
 * writes one. */
export function fileText(name: string, text: string): string {
  return `--- File: ${name} ---\n${text}`;
}

type Part = { type: string; text?: string; image?: string; filename?: string };

/** The fields of an assistant-ui message this module reads. */
export type Carrier = {
  content: readonly Part[];
  attachments?: readonly {
    type?: string;
    name?: string;
    content?: readonly Part[];
  }[];
};

/**
 * Everything a message carries beside its text: the files added to a
 * user turn, or the images an assistant turn holds as parts.
 */
export function attachedTo(message: Carrier): Attached[] {
  const out: Attached[] = [];
  const image = (part: Part, name: string) => {
    if (isImageData(part.image)) out.push({ kind: "image", name, data: part.image });
  };
  for (const part of message.content) {
    if (part.type === "image") image(part, part.filename ?? "image");
  }
  for (const file of message.attachments ?? []) {
    const name = file.name ?? "file";
    for (const part of file.content ?? []) {
      if (part.type === "image") image(part, name);
      else if (part.type === "text" && typeof part.text === "string")
        out.push({ kind: "text", name, data: part.text });
    }
  }
  return out;
}

/** Stored attachments, checked: the store returns whatever was written. */
export function parseAttached(value: unknown): Attached[] {
  if (!Array.isArray(value)) return [];
  return value.flatMap((entry): Attached[] => {
    const { kind, name, data } = (entry ?? {}) as Partial<Attached>;
    if (typeof name !== "string" || typeof data !== "string") return [];
    if (kind === "text") return [{ kind, name, data }];
    if (kind === "image" && isImageData(data)) return [{ kind, name, data }];
    return [];
  });
}

/** One attachment as an assistant-ui part. */
export function toPart(file: Attached) {
  return file.kind === "image"
    ? { type: "image" as const, image: file.data, filename: file.name }
    : { type: "text" as const, text: file.data };
}

/** The attachments of a restored user turn, as assistant-ui holds them. */
export function toAttachments(id: string, files: readonly Attached[]) {
  return files.map((file, i) => ({
    id: `${id}-${i}`,
    type: file.kind === "image" ? ("image" as const) : ("document" as const),
    name: file.name,
    status: { type: "complete" as const },
    content: [toPart(file)],
  }));
}
