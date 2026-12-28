// A dropped, pasted or picked file, turned into something a message can
// hold (`lib/attachments.ts`).
//
// frink decodes PNG and JPEG and refuses every other format by name, as
// it should; the browser decodes more. So an image is drawn once here and
// sent as one of those two, upright (a phone photo's rotation is a tag
// the server does not read) and no larger than `MAX_IMAGE_SIDE`.

import type { AttachmentAdapter, PendingAttachment } from "@assistant-ui/react";
import { fmtBytes } from "@/lib/format";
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
  "image/png,image/jpeg,image/webp,image/gif,image/bmp,image/avif,.heic,.heif," +
  "text/*,application/json,.md,.rs,.py,.ts,.tsx,.js,.go,.c,.h,.cpp,.java,.toml,.yaml,.yml,.csv,.log,.sh,.sql,.svg";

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

async function readText(file: File): Promise<string> {
  if (file.size > MAX_TEXT_BYTES)
    throw new Error(
      `${file.name} is ${fmtBytes(file.size)}. A text file can be at most ${fmtBytes(MAX_TEXT_BYTES)}, or it would fill the model's context.`,
    );
  const text = await file.text();
  if (text.includes("\0")) throw new Error(`${file.name} is not a text file.`);
  return text;
}

async function read(file: File, imageRefusal: string | null): Promise<Attached> {
  const kind = fileKind(file);
  if (kind === "image") {
    if (imageRefusal) throw new Error(imageRefusal);
    return { kind, name: file.name || "image", data: await readImage(file, file.name || "image") };
  }
  if (kind === "text") return { kind, name: file.name, data: await readText(file) };
  throw new Error(
    `${file.name} cannot be added. Images and text files can; PDF, audio and video cannot.`,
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
          type: attached.kind === "image" ? "image" : "document",
          name: attached.name,
          contentType: file.type,
          file,
          content: [toPart(attached)],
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
