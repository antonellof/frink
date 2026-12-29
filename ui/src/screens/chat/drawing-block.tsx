import { useEffect, useState } from "react";
import { useAuiState } from "@assistant-ui/react";
import type { SyntaxHighlighterProps } from "@assistant-ui/react-markdown";
import { Button } from "@/components/ui/button";
import { CopyButton } from "@/components/ui/copy-button";
import { ImageView } from "@/components/ui/image-view";
import type { DrawingKind } from "@/lib/drawing";
import { draw } from "@/screens/chat/draw";
import { HighlightedCode } from "@/screens/chat/code";

type Drawn = { code: string; url: string } | { code: string; error: string };

/** A fence that is a drawing, drawn once the answer is all there, with the
 * code behind it. */
export function DrawingBlock({
  kind,
  language,
  code,
  components: { Pre, Code },
}: SyntaxHighlighterProps & { kind: DrawingKind }) {
  const isRunning = useAuiState((s) => s.message.status?.type === "running");
  const [showCode, setShowCode] = useState(false);
  const [drawn, setDrawn] = useState<Drawn | null>(null);

  useEffect(() => {
    if (isRunning) return;
    let live = true;
    draw(kind, code).then(
      (url) => live && setDrawn({ code, url }),
      (cause: unknown) =>
        live && setDrawn({ code, error: cause instanceof Error ? cause.message : String(cause) }),
    );
    return () => {
      live = false;
    };
  }, [isRunning, kind, code]);

  const now = drawn?.code === code ? drawn : null;
  const url = now && "url" in now ? now.url : null;
  return (
    <>
      <div className="aui-code-header flex items-center gap-2 bg-inset px-3 py-1.5">
        <span className="font-mono text-2xs tracking-wide text-faint uppercase">{language}</span>
        <span className="flex-1" />
        {url ? (
          <Button variant="ghost" size="sm" aria-pressed={showCode} onClick={() => setShowCode(!showCode)}>
            {showCode ? "Drawing" : "Code"}
          </Button>
        ) : null}
        <CopyButton getText={() => code} label="Copy code" />
      </div>
      {url && !showCode ? (
        <div className="mb-3 flex justify-center rounded-b-lg border border-line bg-white p-3">
          <ImageView src={url} name={kind === "svg" ? "drawing" : "diagram"} className="max-h-[70vh] max-w-full bg-white" plain />
        </div>
      ) : (
        <Pre>
          <HighlightedCode as={Code} language={language} code={code} />
        </Pre>
      )}
      {now && "error" in now ? (
        <p className="mt-1 text-xs text-muted" title={now.error}>
          This could not be drawn. {now.error.split("\n")[0]}
        </p>
      ) : null}
    </>
  );
}
