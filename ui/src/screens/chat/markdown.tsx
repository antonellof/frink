import { memo } from "react";
import {
  MarkdownTextPrimitive,
  unstable_memoizeMarkdownComponents as memoizeMarkdownComponents,
  type CodeHeaderProps,
  type SyntaxHighlighterProps,
} from "@assistant-ui/react-markdown";
import remarkGfm from "remark-gfm";
import { CopyButton } from "@/components/ui/copy-button";
import {
  mathRehypePlugins,
  mathRemarkPlugins,
  normaliseMath,
} from "@/screens/chat/math";
import { drawingKind } from "@/lib/drawing";
import { runnableLanguage } from "@/lib/run-code";
import { lineBreaks } from "@/lib/line-breaks";
import { HighlightedCode } from "./code";
import { DrawingBlock } from "./drawing-block";
import { RunCodeBlock } from "./run-code-block";

// Rendering untrusted model output.
//
// The property the hand-written renderer had must survive the move to a
// library: a model's `<script>` has to reach the screen as the literal
// characters the model wrote, never as markup. `react-markdown` — which
// is what this primitive wraps — gives that BY CONSTRUCTION rather than
// by sanitising: it builds a React element tree from the mdast and has
// no raw-HTML path at all unless `rehype-raw` is added to the pipeline.
// It is not added here, and must not be. `remark-gfm` only adds tables,
// strikethrough, task lists and autolinks — no HTML. Math (`./math.ts`)
// adds remark-math and rehype-katex: KaTeX builds its own element tree
// from a parse of the formula, with `trust: false`, so it is not a raw
// HTML path either.
//
// Links get the same treatment they had before: react-markdown's default
// `urlTransform` drops anything that is not a safe scheme, so a
// `javascript:` href in a model's answer renders inert. The `rel` below
// is belt-and-braces on top of that.
//
// A JavaScript, Python or HTML fence is rendered whole by `RunCodeBlock`,
// header included, so it can put a run bar right under the code and
// the output right under the bar. Running is an explicit click, in a browser sandbox;
// see `lib/run-code.ts`.
//
// A Mermaid or SVG fence is drawn by `DrawingBlock` as an `<img>`, which
// runs no script and is no HTML path either: see `lib/drawing.ts`.

function CodeHeader({ language, code }: CodeHeaderProps) {
  if (runnableLanguage(language) || drawingKind(language, code)) return null;
  return (
    <div className="aui-code-header flex items-center gap-2 bg-inset px-3 py-1.5">
      <span className="font-mono text-2xs tracking-wide text-faint uppercase">
        {language || "text"}
      </span>
      <span className="flex-1" />
      <CopyButton getText={() => code} label="Copy code" />
    </div>
  );
}

function SyntaxHighlighter(props: SyntaxHighlighterProps) {
  const run = runnableLanguage(props.language);
  if (run) return <RunCodeBlock {...props} run={run} />;
  const drawing = drawingKind(props.language, props.code);
  if (drawing) return <DrawingBlock {...props} kind={drawing} />;
  const { Pre, Code } = props.components;
  return (
    <Pre>
      <HighlightedCode as={Code} language={props.language} code={props.code} />
    </Pre>
  );
}

const components = memoizeMarkdownComponents({
  // Arabic and Hebrew paragraphs run the way they are read.
  p: (props) => <p dir="auto" {...props} />,
  li: (props) => <li dir="auto" {...props} />,
  blockquote: (props) => <blockquote dir="auto" {...props} />,
  CodeHeader,
  SyntaxHighlighter,
  a: (props) => (
    <a target="_blank" rel="noopener noreferrer nofollow" {...props} />
  ),
});

export const MarkdownText = memo(function MarkdownText() {
  return (
    <MarkdownTextPrimitive
      className="aui-md"
      remarkPlugins={[remarkGfm, ...mathRemarkPlugins, lineBreaks]}
      rehypePlugins={mathRehypePlugins}
      preprocess={normaliseMath}
      components={components}
      // Smooth reveal is assistant-ui's own animation over text it has
      // already received. It is a rendering rate, not a measurement, and
      // nothing downstream reads it as one.
      smooth
      defer
    />
  );
});
