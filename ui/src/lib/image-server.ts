// Pictures, from a server that is not frink.
//
// frink generates text and does not generate images (ADR 0012), so this
// talks to a second server the user runs and names on the Connect screen:
// anything with OpenAI's `POST /v1/images/generations`, such as
// stable-diffusion.cpp's `sd-server`. Unset, the feature is off. The
// frink API key is never sent there.

import { IMAGE_REQUEST_KEY, isImageData } from "./attachments.ts";

const STORAGE = "frink.studio.imageServer.v1";

export type ImageServer = {
  /** Origin, without `/v1`. Empty is off. */
  base: string;
  /** Its own bearer key, when it needs one. */
  key: string;
  /** Sent as `model` when set; a one-model server needs none. */
  model: string;
};

/** The address this build or dev server was started with, used until one
 * is saved on Connect: `VITE_IMAGE_SERVER=http://127.0.0.1:8368`. */
const PRESET = imageBase(import.meta.env?.VITE_IMAGE_SERVER ?? "") ?? "";

export const NO_IMAGE_SERVER: ImageServer = { base: "", key: "", model: "" };

export const IMAGE_SIZES = ["512x512", "768x768", "1024x1024", "1536x1024", "1024x1536"] as const;
export type ImageSize = (typeof IMAGE_SIZES)[number];

/** OpenAI's `quality`, for a server that reads it. */
export const IMAGE_QUALITIES = ["low", "medium", "high"] as const;
/** The sampling steps offered for stable-diffusion.cpp. */
export const IMAGE_STEPS = [4, 8, 20, 30, 50] as const;

/** What a user turn carries when it asked for an image. Neither `quality`
 * nor `steps` leaves the choice to the image server. */
export type ImageRequest = {
  size: ImageSize;
  quality?: (typeof IMAGE_QUALITIES)[number];
  steps?: (typeof IMAGE_STEPS)[number];
};

export function parseImageRequest(value: unknown): ImageRequest | null {
  const { size, quality, steps } = (value ?? {}) as Partial<ImageRequest>;
  if (!IMAGE_SIZES.includes(size as ImageSize)) return null;
  return {
    size: size as ImageSize,
    ...(quality && IMAGE_QUALITIES.includes(quality) ? { quality } : {}),
    ...(steps && IMAGE_STEPS.includes(steps) ? { steps } : {}),
  };
}

const LAST_KEY = "frink.studio.imageRequest.v1";

/** The settings last used, for the next image. The first is the size
 * current models are made for, and the smallest OpenAI's take. */
export function lastImageRequest(): ImageRequest {
  try {
    const last = parseImageRequest(JSON.parse(localStorage.getItem(LAST_KEY) ?? "null"));
    if (last) return last;
  } catch {
    /* no storage, or not ours */
  }
  return { size: "1024x1024" };
}

export function rememberImageRequest(request: ImageRequest): void {
  try {
    localStorage.setItem(LAST_KEY, JSON.stringify(request));
  } catch {
    /* a private window: the choice lasts until the page closes */
  }
}

/**
 * How a server is told how much work to put into an image.
 *
 * stable-diffusion.cpp does not read OpenAI's `quality`. It takes a number
 * of steps, unless it was started with a fixed schedule (`--sigmas`), whose
 * length is the number of steps: then there is nothing to choose.
 */
export type ImageControl = "steps" | "quality" | "none";

/** What an image server says of itself. */
export type ImageServerInfo = {
  /** What to call its model: the file's name where it is told. */
  model: string;
  control: ImageControl;
};

/** Asked each time: the server at an address can be restarted with another
 * model. Rejects when nothing answers there. */
export async function imageServerInfo(server: ImageServer): Promise<ImageServerInfo> {
  const init = {
    headers: server.key ? { Authorization: `Bearer ${server.key}` } : undefined,
    signal: AbortSignal.timeout(10_000),
  };
  const read = async (path: string) => {
    const response = await fetch(`${server.base}${path}`, init);
    return response.ok ? ((await response.json().catch(() => null)) as unknown) : null;
  };
  const said = (await read("/sdcpp/v1/capabilities")) as {
    model?: { stem?: unknown };
    defaults?: { sample_params?: { custom_sigmas?: unknown[] | null } };
  } | null;
  const sampling = said?.defaults?.sample_params;
  const stem = said?.model?.stem;
  let model = server.model || (typeof stem === "string" ? stem : "");
  if (!model) {
    const list = (await read("/v1/models")) as { data?: { id?: unknown }[] } | null;
    const id = list?.data?.[0]?.id;
    model = typeof id === "string" && id ? id : new URL(server.base).host;
  }
  return {
    model,
    control: !sampling ? "quality" : sampling.custom_sigmas?.length ? "none" : "steps",
  };
}

/** The image request in a message's `metadata.custom`, if it is one. */
export function imageRequestIn(
  custom: Record<string, unknown> | undefined,
): ImageRequest | null {
  return parseImageRequest(custom?.[IMAGE_REQUEST_KEY]);
}

/** An address as typed, to the origin the route is added to. `null` when
 * it is not an http(s) address. */
export function imageBase(typed: string): string | null {
  const text = typed.trim();
  if (!text) return "";
  try {
    const url = new URL(text);
    if (url.protocol !== "http:" && url.protocol !== "https:") return null;
    if (url.username || url.password || url.search || url.hash) return null;
    return `${url.origin}${url.pathname}`.replace(/\/+$/, "").replace(/\/v1$/, "");
  } catch {
    return null;
  }
}

let cached: ImageServer | null = null;
const listeners = new Set<() => void>();

export function imageServer(): ImageServer {
  if (cached) return cached;
  let saved: Partial<ImageServer> = {};
  try {
    saved = (JSON.parse(localStorage.getItem(STORAGE) ?? "{}") ?? {}) as Partial<ImageServer>;
  } catch {
    /* private browsing, or a blob this app did not write */
  }
  const text = (value: unknown) => (typeof value === "string" ? value : "");
  cached = {
    // Saved as empty is off, which is not the same as never saved.
    base: saved.base === undefined ? PRESET : (imageBase(text(saved.base)) ?? ""),
    key: text(saved.key),
    model: text(saved.model),
  };
  return cached;
}

export function setImageServer(next: ImageServer): void {
  cached = next;
  try {
    localStorage.setItem(STORAGE, JSON.stringify(next));
  } catch {
    /* private browsing: it applies until the tab closes */
  }
  for (const listener of listeners) listener();
}

export function onImageServerChange(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

/** Base64 image bytes to a data URL, typed by what the bytes are. */
export function imageDataUrl(b64: string): string | null {
  const type = b64.startsWith("iVBOR")
    ? "png"
    : b64.startsWith("/9j/")
      ? "jpeg"
      : b64.startsWith("UklGR")
        ? "webp"
        : null;
  const url = type && `data:image/${type};base64,${b64}`;
  return isImageData(url) ? url : null;
}

type ImagesBody = {
  data?: { b64_json?: string; url?: string }[];
  error?: { message?: string } | string;
  message?: string;
};

/** One image for `prompt`, as a data URL. */
export async function generateImage(
  server: ImageServer,
  prompt: string,
  { size, quality, steps }: ImageRequest,
  signal?: AbortSignal,
): Promise<string> {
  // Asked again here: a retried message may go to another server than the
  // one its settings were chosen for.
  const control =
    quality || steps
      ? await imageServerInfo(server).then((info) => info.control, () => null)
      : null;
  const extra =
    control === "steps" && steps
      ? ` <sd_cpp_extra_args>${JSON.stringify({ sample_params: { sample_steps: steps } })}</sd_cpp_extra_args>`
      : "";
  let response: Response;
  try {
    response = await fetch(`${server.base}/v1/images/generations`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...(server.key ? { Authorization: `Bearer ${server.key}` } : {}),
      },
      body: JSON.stringify({
        ...(server.model ? { model: server.model } : {}),
        prompt: prompt + extra,
        n: 1,
        size,
        ...(control === "quality" && quality ? { quality } : {}),
        response_format: "b64_json",
      }),
      signal,
    });
  } catch (cause) {
    if (cause instanceof Error && cause.name === "AbortError") throw cause;
    throw new Error(
      `The image server at ${server.base} could not be reached. Check that it is running and ` +
        "that it allows requests from this page (for stable-diffusion.cpp, " +
        "--cors-origins with this page's address).",
      { cause },
    );
  }
  const text = await response.text();
  let body: ImagesBody = {};
  try {
    body = (JSON.parse(text) ?? {}) as ImagesBody;
  } catch {
    /* reported below, with the status */
  }
  if (!response.ok) {
    const said =
      (typeof body.error === "string" ? body.error : body.error?.message) ||
      body.message ||
      text.slice(0, 300) ||
      response.statusText;
    throw new Error(`The image server answered ${response.status}: ${said}`);
  }
  const first = body.data?.[0];
  const image = first?.b64_json ? imageDataUrl(first.b64_json) : null;
  if (image) return image;
  throw new Error(
    first?.url
      ? "The image server answered with a link instead of the image. Studio asks for b64_json so that the image can be saved with the chat."
      : "The image server's answer holds no PNG, JPEG or WebP image.",
  );
}

const DRAW =
  /^\W*(?:(?:please|can you|could you|per favore|puoi)\s+)*(?:draw|paint|sketch|disegna|dipingi|disegnami)\b/i;
const MAKE =
  /^\W*(?:(?:please|can you|could you|per favore|puoi)\s+)*(?:generate|create|make|render|design|genera|crea|generami|creami|fammi)\b(?:\W+[\p{L}\p{N}'’]+){0,4}?\W+(?:image|picture|photo|illustration|drawing|painting|logo|immagine|foto|disegno|illustrazione)\b/iu;

/**
 * Whether what is being typed reads like a request for a picture.
 *
 * It only ever makes Chat OFFER the image server; it never decides where
 * a message goes. A text model asked to draw answers in words, which is
 * a confusing way to learn that the button was somewhere else.
 */
export function asksForImage(text: string): boolean {
  return /^\/image\b/i.test(text) || DRAW.test(text) || MAKE.test(text);
}

/** The prompt after `/image `, or null when it is not that command. The
 * space is what ends the command, so `/images` stays text. */
export function imageCommand(text: string): string | null {
  return /^\/image\s([\s\S]*)$/i.exec(text)?.[1]?.trimStart() ?? null;
}
