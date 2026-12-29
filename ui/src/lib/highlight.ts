// Code, coloured by what each word is.
//
// lowlight gives a tree, not markup, so a model's `<script>` stays the
// characters it wrote: the tree becomes React elements like the rest of
// an answer. It is loaded with the first block that needs it.

import type { Root } from "hast";

/** Past this a block is shown plain: every new token reads it again. */
export const HIGHLIGHT_MAX_CHARS = 40_000;

type Highlighter = (language: string, code: string) => Root | null;

let loaded: Highlighter | null = null;
let loading: Promise<Highlighter> | null = null;

export function loadHighlighter(): Promise<Highlighter> {
  loading ??= import("lowlight").then(({ common, createLowlight }) => {
    const lowlight = createLowlight(common);
    loaded = (language, code) => {
      if (code.length > HIGHLIGHT_MAX_CHARS || !lowlight.registered(language)) return null;
      return lowlight.highlight(language, code);
    };
    return loaded;
  });
  // A failed download is tried again by the next block.
  loading.catch(() => (loading = null));
  return loading;
}

/** The highlighter, if it has arrived. */
export const highlighter = () => loaded;
