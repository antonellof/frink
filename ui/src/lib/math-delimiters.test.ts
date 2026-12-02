// The math pre-pass's contract: every delimiter a model writes reaches
// remark-math as a dollar form, prose dollars never pair, and code is
// returned byte for byte.

import assert from "node:assert/strict";
import { test } from "node:test";

import { normaliseMath } from "./math-delimiters.ts";

test("the zeta example renders as a display block with the prose after it", () => {
  const src =
    "$$ \\zeta(s) = \\sum_{n=1}^{\\infty} \\frac{1}{n^s} $$ This is the Riemann zeta function.";
  assert.equal(
    normaliseMath(src),
    "$$\n\\zeta(s) = \\sum_{n=1}^{\\infty} \\frac{1}{n^s}\n$$\nThis is the Riemann zeta function.",
  );
});

test("a display formula already on its own lines stays a block", () => {
  assert.equal(normaliseMath("$$\nx^2\n$$\nafter"), "$$\nx^2\n$$\nafter");
});

test("a display pair mid-line stays inline", () => {
  assert.equal(normaliseMath("so $$x^2$$ grows"), "so $$x^2$$ grows");
});

test("\\[ \\] becomes display math, as a block when it opens a line", () => {
  assert.equal(
    normaliseMath("\\[ a^2 + b^2 = c^2 \\]"),
    "$$\na^2 + b^2 = c^2\n$$",
  );
  assert.equal(
    normaliseMath("where\n\\[\n  E = mc^2\n\\]\nholds"),
    "where\n$$\nE = mc^2\n$$\nholds",
  );
  assert.equal(normaliseMath("so \\[x\\] here"), "so $$x$$ here");
});

test("a LaTeX newline inside \\[ \\] is not the closer", () => {
  assert.equal(normaliseMath("\\[ a \\\\ b \\]"), "$$\na \\\\ b\n$$");
});

test("a display block inside a list item keeps the item's indent", () => {
  assert.equal(
    normaliseMath("- item\n\n  \\[x\\] then"),
    "- item\n\n  $$\n  x\n  $$\n  then",
  );
});

test("\\( \\) becomes inline math", () => {
  assert.equal(
    normaliseMath("Let \\( f(x) = x^2 \\) and \\(g\\)."),
    "Let $f(x) = x^2$ and $g$.",
  );
});

test("single-dollar math follows Pandoc's rule", () => {
  assert.equal(normaliseMath("$x$ and $E = mc^2$"), "$x$ and $E = mc^2$");
  assert.equal(normaliseMath("$5$"), "$5$");
});

test("currency never pairs", () => {
  assert.equal(normaliseMath("costs $5 and $10"), "costs \\$5 and \\$10");
  assert.equal(normaliseMath("$5-$10 a night"), "\\$5-\\$10 a night");
  assert.equal(normaliseMath("$ 5 and 6 $"), "\\$ 5 and 6 \\$");
  assert.equal(normaliseMath("just $20."), "just \\$20.");
});

test("a single-dollar pair does not cross a blank line", () => {
  assert.equal(normaliseMath("a $x\n\ny$ b"), "a \\$x\n\ny\\$ b");
});

test("an escaped dollar is left alone", () => {
  assert.equal(normaliseMath("a \\$5 b \\$x\\$"), "a \\$5 b \\$x\\$");
});

test("fenced code is untouched, closed or still streaming", () => {
  const fenced = "```python\nprice = '$5 and $10'\nm = r'\\[x\\]'\n```\n";
  assert.equal(normaliseMath(fenced), fenced);
  const tilde = "~~~\n$$ \\( $x$\n~~~\n";
  assert.equal(normaliseMath(tilde), tilde);
  const open = "text $x$\n```sh\necho $HOME \\(";
  assert.equal(normaliseMath(open), open);
  const listed = "1. step\n   ```js\n   const s = `$${a}`;\n   ```\n";
  assert.equal(normaliseMath(listed), listed);
});

test("text after a closed fence is still normalised", () => {
  assert.equal(
    normaliseMath("```\n$a\n```\nthen \\(x\\)"),
    "```\n$a\n```\nthen $x$",
  );
});

test("inline code spans are untouched", () => {
  assert.equal(
    normaliseMath("run `echo $HOME` for $5"),
    "run `echo $HOME` for \\$5",
  );
  assert.equal(normaliseMath("``a ` \\(b\\) $c``"), "``a ` \\(b\\) $c``");
  // An unclosed backtick run is literal, and what follows is prose.
  assert.equal(normaliseMath("a ` \\(x\\)"), "a ` $x$");
});

test("an unclosed opener mid-stream shows its source", () => {
  assert.equal(normaliseMath("$$\n\\frac{1"), "\\$\\$\n\\frac{1");
  assert.equal(normaliseMath("so \\[ \\frac{1"), "so \\\\[ \\frac{1");
  assert.equal(normaliseMath("so \\( x"), "so \\\\( x");
  assert.equal(normaliseMath("so $\\frac{1"), "so \\$\\frac{1");
});

test("text without math is returned unchanged", () => {
  const plain = "# Title\n\n- a [link](https://x.y) and **bold**\n";
  assert.equal(normaliseMath(plain), plain);
});
