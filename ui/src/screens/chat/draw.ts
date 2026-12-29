import { drawingSize, type DrawingKind } from "@/lib/drawing";

let count = 0;

/** Mermaid is large, so it is fetched for the first diagram. */
async function mermaidSvg(code: string): Promise<string> {
  const { default: mermaid } = await import("mermaid");
  mermaid.initialize({
    startOnLoad: false,
    // A diagram's own settings cannot change this one.
    securityLevel: "stricter",
    // An `<img>` has only the system's fonts.
    fontFamily: "sans-serif",
  });
  return (await mermaid.render(`drawing-${++count}`, code)).svg;
}

/** The drawing as an image's address. It throws where there is none. */
export async function draw(kind: DrawingKind, code: string): Promise<string> {
  const source = kind === "mermaid" ? await mermaidSvg(code) : code.trim();
  // An `<img>` takes no SVG without its namespace, and models forget it.
  const named = /<svg[^>]*\sxmlns\s*=/i.test(source)
    ? source
    : source.replace(/<svg/i, '<svg xmlns="http://www.w3.org/2000/svg"');
  const root = new DOMParser().parseFromString(named, "image/svg+xml").documentElement;
  if (root.localName !== "svg" || root.querySelector("parsererror"))
    throw new Error("It is not complete, or not an SVG.");
  const size = drawingSize({
    width: root.getAttribute("width"),
    height: root.getAttribute("height"),
    viewBox: root.getAttribute("viewBox"),
  });
  if (size) {
    root.setAttribute("width", String(size.width));
    root.setAttribute("height", String(size.height));
  }
  const url = `data:image/svg+xml,${encodeURIComponent(new XMLSerializer().serializeToString(root))}`;
  const image = new Image();
  image.src = url;
  await image.decode();
  return url;
}
