import type { ComponentProps } from "react";
import type { MarkdownTextPrimitive } from "@assistant-ui/react-markdown";
import remarkMath from "remark-math";
import rehypeKatex, { type Options as KatexOptions } from "rehype-katex";
import "katex/dist/katex.min.css";

export { normaliseMath } from "@/lib/math-delimiters";

// LaTeX in model answers, rendered by KaTeX.
//
// The delimiters are normalised first (`lib/math-delimiters.ts`), so
// remark-math only ever sees `$...$` and `$$...$$`, and a prose dollar
// arrives escaped. The stylesheet and its fonts are bundled by Vite from
// the `katex` package; nothing is fetched from a CDN.
//
// KaTeX's output is HTML built by KaTeX from a parse of the formula, not
// the model's text passed through, and the options below keep it that
// way for untrusted input:
//
// - `trust: false` refuses `\href`, `\url`, `\includegraphics` and the
//   `\htmlClass` / `\htmlId` / `\htmlStyle` / `\htmlData` family. The
//   command's source is shown instead; no link or attribute is emitted.
// - `maxSize` caps a user-specified dimension (`\rule{1000em}{1000em}`)
//   so a formula cannot paint over the page. `maxExpand` keeps KaTeX's
//   default cap on macro expansion, which stops a self-referential
//   `\def` from hanging the tab.
// - A formula KaTeX cannot parse renders as its source text, never a
//   thrown error: rehype-katex catches the throw itself and re-renders
//   with `throwOnError: false` (which is why that key is not settable
//   here). `errorColor` makes that source the surrounding text colour,
//   since the app spends hue only on state and a model's typo is not one.
// - `strict: "ignore"`: non-LaTeX input KaTeX accepts anyway (unicode
//   in math mode, say) renders without a console warning per token.
const katexOptions: KatexOptions = {
  trust: false,
  strict: "ignore",
  errorColor: "currentColor",
  maxSize: 20,
  maxExpand: 1000,
};

type Plugins = NonNullable<
  ComponentProps<typeof MarkdownTextPrimitive>["remarkPlugins"]
>;

export const mathRemarkPlugins: Plugins = [remarkMath];
export const mathRehypePlugins: Plugins = [[rehypeKatex, katexOptions]];
