import { isValidElement, memo, type ReactNode } from "react";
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
import { otherTarget } from "@/lib/link-target";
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

function CodeHeader(props: CodeHeaderProps) {
  const { language, code } = props;
  return runnableLanguage(language) || drawingKind(language, code) ? null : <PlainHeader {...props} />;
}

function PlainHeader({ language, code }: CodeHeaderProps) {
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
  return <PlainCode {...props} />;
}

function PlainCode({ language, code, components: { Pre, Code } }: SyntaxHighlighterProps) {
  return (
    <Pre>
      <HighlightedCode as={Code} language={language} code={code} />
    </Pre>
  );
}

const shared: Parameters<typeof memoizeMarkdownComponents>[0] = {
  // Arabic and Hebrew paragraphs run the way they are read.
  p: (props) => <p dir="auto" {...props} />,
  li: (props) => <li dir="auto" {...props} />,
  blockquote: (props) => <blockquote dir="auto" {...props} />,
  CodeHeader,
  SyntaxHighlighter,
  a: (props) => (
    <a target="_blank" rel="noopener noreferrer nofollow" {...props} />
  ),
};

const components = memoizeMarkdownComponents(shared);

function textOf(node: ReactNode): string {
  if (Array.isArray(node)) return node.map(textOf).join("");
  if (isValidElement<{ children?: ReactNode }>(node)) return textOf(node.props.children);
  return typeof node === "string" || typeof node === "number" ? String(node) : "";
}

/** For a model that has read files nobody chose to send: the address of a
 * picture would carry what was in them to its host, so none is loaded, and a
 * block of code is code, without Run and without a drawing. */
const quiet = memoizeMarkdownComponents({
  ...shared,
  CodeHeader: PlainHeader,
  SyntaxHighlighter: PlainCode,
  a: ({ children, href = "", ...props }) => {
    const target = otherTarget(textOf(children), href);
    return (
      <>
        <a target="_blank" rel="noopener noreferrer nofollow" href={href} {...props}>
          {children}
        </a>
        {target ? <span className="break-all text-muted"> [goes to {target}]</span> : null}
      </>
    );
  },
  img: ({ src, alt }) => (
    <span className="text-muted">
      [picture, not loaded: {[alt, src].filter(Boolean).join(", ")}]
    </span>
  ),
});

export const MarkdownText = memo(function MarkdownText() {
  return <Markdown components={components} />;
});

export const QuietMarkdown = memo(function QuietMarkdown() {
  return <Markdown components={quiet} />;
});

function Markdown({ components }: { components: typeof quiet }) {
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
}
