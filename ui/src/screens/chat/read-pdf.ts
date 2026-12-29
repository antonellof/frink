// A PDF, as its words or as pictures of its pages. pdf.js is large, so it
// is fetched the first time a PDF is added.

import type { PDFDocumentProxy } from "pdfjs-dist";
import workerUrl from "pdfjs-dist/build/pdf.worker.min.mjs?url";
import { MAX_PDF_PAGES, pagePixels, pageText } from "@/lib/attachments";
import { prefs } from "@/lib/prefs";

const JPEG_QUALITY = 0.85;

export type Pdf = {
  text: () => Promise<string>;
  /** A JPEG data URL for each page. */
  pages: () => Promise<string[]>;
  close: () => void;
};

export async function openPdf(file: File): Promise<Pdf> {
  const pdfjs = await import("pdfjs-dist");
  pdfjs.GlobalWorkerOptions.workerSrc = workerUrl;
  const task = pdfjs.getDocument({ data: new Uint8Array(await file.arrayBuffer()) });
  let doc: PDFDocumentProxy;
  try {
    doc = await task.promise;
  } catch (cause) {
    void task.destroy();
    const locked = cause instanceof Error && cause.name === "PasswordException";
    throw new Error(
      locked ? `${file.name} is locked with a password.` : `${file.name} could not be read as a PDF.`,
      { cause },
    );
  }
  return {
    async text() {
      const pages: string[] = [];
      for (let n = 1; n <= doc.numPages; n++) {
        const { items } = await (await doc.getPage(n)).getTextContent();
        pages.push(pageText(items));
      }
      return pages.join("\n\n").trim();
    },
    async pages() {
      if (doc.numPages > MAX_PDF_PAGES)
        throw new Error(
          `${file.name} has ${doc.numPages} pages. At most ${MAX_PDF_PAGES} can be sent as images.`,
        );
      const images: string[] = [];
      for (let n = 1; n <= doc.numPages; n++) {
        const page = await doc.getPage(n);
        const { width, height } = page.getViewport({ scale: 1 });
        const size = pagePixels(width, height, prefs().pdfDpi);
        const canvas = document.createElement("canvas");
        canvas.width = size.width;
        canvas.height = size.height;
        await page.render({ canvas, viewport: page.getViewport({ scale: size.width / width }) }).promise;
        images.push(canvas.toDataURL("image/jpeg", JPEG_QUALITY));
      }
      return images;
    },
    close: () => void task.destroy(),
  };
}
