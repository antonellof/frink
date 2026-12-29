// A fence that is a drawing: a Mermaid diagram, or an SVG.
//
// It is shown by an `<img>`, never put in the page. There an SVG runs no
// script and fetches nothing, whatever the model wrote in it.

export type DrawingKind = "mermaid" | "svg";

/** Past this it is shown as code: a browser takes seconds to draw it. */
const MAX_CHARS = 500_000;

export function drawingKind(language: string | undefined, code: string): DrawingKind | null {
  if (!code.trim() || code.length > MAX_CHARS) return null;
  const name = language?.toLowerCase();
  if (name === "mermaid") return "mermaid";
  // Models name the fence of an SVG either way.
  const isSvg = /^\s*(<\?xml[^>]*>\s*)?(<!--[\s\S]*?-->\s*)*<svg[\s>]/i.test(code);
  return isSvg && (name === "svg" || name === "xml") ? "svg" : null;
}

/** The size a drawing states, or its `viewBox` has: an `<img>` of one that
 * states none is drawn at a size the browser makes up. */
export function drawingSize(attributes: {
  width: string | null;
  height: string | null;
  viewBox: string | null;
}): { width: number; height: number } | null {
  const pixels = (value: string | null) =>
    value && /^\s*[\d.]+(px)?\s*$/.test(value) ? parseFloat(value) : 0;
  const width = pixels(attributes.width);
  const height = pixels(attributes.height);
  if (width && height) return { width, height };
  const [, , boxWidth, boxHeight] = (attributes.viewBox ?? "").trim().split(/[\s,]+/).map(Number);
  return boxWidth > 0 && boxHeight > 0 ? { width: boxWidth, height: boxHeight } : null;
}
