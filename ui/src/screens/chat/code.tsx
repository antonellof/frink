import { useEffect, useMemo, useState, type ComponentType, type ReactNode } from "react";
import { toJsxRuntime } from "hast-util-to-jsx-runtime";
import { Fragment, jsx, jsxs } from "react/jsx-runtime";
import { highlighter, loadHighlighter } from "@/lib/highlight";

/** A block's code: as elements once the highlighter is here, plain until
 * then and for a language it does not know. */
export function HighlightedCode({
  as: Code,
  language,
  code,
}: {
  as: ComponentType<{ children?: ReactNode }>;
  language: string | undefined;
  code: string;
}) {
  const [highlight, setHighlight] = useState(highlighter);
  useEffect(() => {
    if (highlight || !language) return;
    let live = true;
    loadHighlighter().then(
      (loaded) => live && setHighlight(() => loaded),
      () => {
        /* offline: plain code is still the code */
      },
    );
    return () => {
      live = false;
    };
  }, [highlight, language]);
  const shown = useMemo(() => {
    const tree = language ? highlight?.(language, code) : null;
    return tree ? toJsxRuntime(tree, { Fragment, jsx, jsxs }) : code;
  }, [highlight, language, code]);
  return <Code>{shown}</Code>;
}
