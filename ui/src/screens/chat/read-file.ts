// A dropped, pasted or picked file, turned into something a message can
// hold (`lib/attachments.ts`).
//
// frink decodes PNG and JPEG and refuses every other format by name, as
// it should; the browser decodes more. So an image is drawn once here and
// sent as one of those two, upright (a phone photo's rotation is a tag
// the server does not read) and no larger than `MAX_IMAGE_SIDE`.

import type { AttachmentAdapter, PendingAttachment } from "@assistant-ui/react";
import { fmtBytes } from "@/lib/format";
import { prefs } from "@/lib/prefs";
import {
  fileKind,
  fitWithin,
  MAX_IMAGE_SIDE,
  MAX_TEXT_BYTES,
  toPart,
  type Attached,
} from "@/lib/attachments";

/** What the file picker offers. An image is offered to every model: one
 * that cannot see says so, and says which can. */
export const ACCEPT =
  "image/png,image/jpeg,image/webp,image/gif,image/bmp,image/avif,image/svg+xml,application/pdf,.heic,.heif," +
  "text/*,application/json,.md,.rs,.py,.ts,.tsx,.js,.go,.c,.h,.cpp,.java,.toml,.yaml,.yml,.csv,.log,.sh,.sql";

/** A PNG this small is sent as it is: screenshots and line art keep their
 * sharp edges, which JPEG blurs. */
const KEEP_PNG_BYTES = 1024 * 1024;

const JPEG_QUALITY = 0.9;

function dataUrl(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(reader.error ?? new Error("unreadable"));
    reader.readAsDataURL(blob);
  });
}

/** An image as a PNG or JPEG data URL of a size worth sending. */
export async function readImage(blob: Blob, name: string): Promise<string> {
  let bitmap: ImageBitmap;
  try {
    bitmap = await createImageBitmap(blob, { imageOrientation: "from-image" });
  } catch {
    throw new Error(`${name} could not be read as an image by this browser.`);
  }
  try {
    const size = fitWithin(bitmap.width, bitmap.height, MAX_IMAGE_SIDE);
    const whole = size.width === bitmap.width && size.height === bitmap.height;
    if (whole && blob.type === "image/png" && blob.size <= KEEP_PNG_BYTES) {
      return await dataUrl(blob);
    }
    const canvas = document.createElement("canvas");
    canvas.width = size.width;
    canvas.height = size.height;
    const context = canvas.getContext("2d");
    if (!context) throw new Error(`${name}: this browser gave no canvas to draw it on.`);
    // JPEG has no transparency, and what is left behind it is black.
    context.fillStyle = "white";
    context.fillRect(0, 0, size.width, size.height);
    context.imageSmoothingQuality = "high";
    context.drawImage(bitmap, 0, 0, size.width, size.height);
    return canvas.toDataURL("image/jpeg", JPEG_QUALITY);
  } finally {
    bitmap.close();
  }
}

/** Drawn by an `<img>`, where an SVG runs no script and fetches nothing. */
async function readSvg(file: File): Promise<string> {
  const url = URL.createObjectURL(file);
  try {
    const image = new Image();
    image.src = url;
    await image.decode().catch(() => {
      throw new Error(`${file.name} could not be read as an image by this browser.`);
    });
    // One that states no size is drawn at one worth looking at.
    const width = image.naturalWidth || 1024;
    const height = image.naturalHeight || 1024;
    const scale = Math.max(1, 1024 / Math.max(width, height));
    const size = fitWithin(width * scale, height * scale, MAX_IMAGE_SIDE);
    const canvas = document.createElement("canvas");
    canvas.width = size.width;
    canvas.height = size.height;
    const context = canvas.getContext("2d");
    if (!context) throw new Error(`${file.name}: this browser gave no canvas to draw it on.`);
    context.fillStyle = "white";
    context.fillRect(0, 0, size.width, size.height);
    context.drawImage(image, 0, 0, size.width, size.height);
    return canvas.toDataURL("image/png");
  } finally {
    URL.revokeObjectURL(url);
  }
}

/** The PDF's words; or its pages as images, where that is asked for or it
 * has no words, as a scan has none. */
async function readPdf(file: File, imageRefusal: string | null): Promise<Attached[]> {
  const pdf = await (await import("@/screens/chat/read-pdf")).openPdf(file);
  try {
    const text = prefs().pdfAsImages && !imageRefusal ? "" : await pdf.text();
    if (text) {
      checkTextSize(file.name, new Blob([text]).size);
      return [{ kind: "text", name: file.name, data: text }];
    }
    if (imageRefusal)
      throw new Error(`${file.name} has no text in it, only images. ${imageRefusal}`);
    const pages = await pdf.pages();
    return pages.map((data) => ({ kind: "image", name: file.name, data }));
  } finally {
    pdf.close();
  }
}

function checkTextSize(name: string, bytes: number) {
  if (bytes > MAX_TEXT_BYTES)
    throw new Error(
      `${name} is ${fmtBytes(bytes)}. A text file can be at most ${fmtBytes(MAX_TEXT_BYTES)}, or it would fill the model's context.`,
    );
}

async function readText(file: File): Promise<string> {
  checkTextSize(file.name, file.size);
  const text = await file.text();
  if (text.includes("\0")) throw new Error(`${file.name} is not a text file.`);
  return text;
}

async function read(file: File, imageRefusal: string | null): Promise<Attached[]> {
  const kind = fileKind(file);
  if (kind === "image") {
    if (imageRefusal) throw new Error(imageRefusal);
    const name = file.name || "image";
    return [{ kind, name, data: await readImage(file, name) }];
  }
  if (kind === "pdf") return readPdf(file, imageRefusal);
  if (kind === "svg" && !imageRefusal)
    return [{ kind: "image", name: file.name, data: await readSvg(file) }];
  // To a model that cannot see, a drawing is the text it is written in.
  if (kind) return [{ kind: "text", name: file.name, data: await readText(file) }];
  throw new Error(
    `${file.name} cannot be added. Images, PDF and text files can; audio and video cannot.`,
  );
}

/**
 * assistant-ui's attachment adapter. A file is read when it is added, not
 * when the message is sent, so one that cannot be read says so while the
 * message is still being written.
 *
 * assistant-ui drops a rejection from paste and drop, so the reason goes
 * to `onError` as well.
 */
export function attachmentAdapter(deps: {
  imageRefusal: () => string | null;
  onError: (message: string | null) => void;
}): AttachmentAdapter {
  return {
    // Checked in `read`, whose refusals say what to do.
    accept: "*",
    async add({ file }) {
      try {
        const attached = await read(file, deps.imageRefusal());
        deps.onError(null);
        return {
          id: crypto.randomUUID?.() ?? `${Date.now()}-${Math.random()}`,
          type: attached[0].kind === "image" ? "image" : "document",
          name: attached[0].name,
          contentType: file.type,
          file,
          content: attached.map(toPart),
          status: { type: "requires-action", reason: "composer-send" },
        } satisfies PendingAttachment;
      } catch (cause) {
        deps.onError(cause instanceof Error ? cause.message : String(cause));
        throw cause;
      }
    },
    async send({ file: _file, ...attachment }) {
      return {
        ...attachment,
        content: attachment.content ?? [],
        status: { type: "complete" },
      };
    },
    async remove() {
      deps.onError(null);
    },
  };
}
