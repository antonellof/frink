// The palette, asserted rather than promised.
//
// Three invariants live in `index.css` as prose, and prose does not fail a
// build. Each of these has a silent failure mode: a token added to one
// theme and not the other renders as an unresolved `var()` (transparent,
// in exactly one theme, on exactly one screen); a `--color-*` pointing at
// a token that was renamed emits no CSS at all, so the utility class just
// stops working; and a second hue creeping into the page is invisible in
// a diff of oklch triples.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { test } from "node:test";

import { THEME_KEY } from "./theme.ts";

const css = readFileSync(
  join(dirname(fileURLToPath(import.meta.url)), "..", "index.css"),
  "utf8",
);

/** The tokens that name a state. */
const SEMANTIC = ["ok", "ok-soft", "warn", "warn-soft", "err", "err-soft"];

/** `--name: value` pairs from one brace-delimited block. */
function declarations(block: string): Map<string, string> {
  const out = new Map<string, string>();
  for (const [, name, value] of block.matchAll(/(--[\w-]+)\s*:\s*([^;]+);/g)) {
    out.set(name, value.trim());
  }
  return out;
}

/** The block that `selector` opens, up to its closing brace. */
function blockOf(source: string, selector: string): string {
  const open = source.indexOf(`${selector} {`);
  assert.notEqual(open, -1, `expected a ${selector} block`);
  const close = source.indexOf("}", open);
  assert.notEqual(close, -1, `unterminated ${selector} block`);
  return source.slice(open, close);
}

const light = declarations(blockOf(css, ":root"));
const dark = declarations(blockOf(css, ':root[data-theme="dark"]'));

test("the two themes define the same token names", () => {
  assert.deepEqual([...dark.keys()].sort(), [...light.keys()].sort());
  assert.ok(light.size > 20, "suspiciously few tokens parsed");
});

test("every Tailwind colour points at a token that exists", () => {
  const theme = css.slice(css.indexOf("@theme inline"));
  const refs = [...theme.matchAll(/--color-[\w-]+\s*:\s*var\((--[\w-]+)\)/g)];
  assert.ok(refs.length > 10, "suspiciously few --color-* mappings parsed");
  for (const [, token] of refs) {
    assert.ok(light.has(token), `--color-* points at unknown ${token}`);
  }
});

test("the light theme leans to the brand's blue, and the dark one is grey", () => {
  for (const [theme, tokens] of [
    ["light", light],
    ["dark", dark],
  ] as const) {
    for (const [name, value] of tokens) {
      const oklch = /^oklch\(\s*[\d.]+\s+([\d.]+)\s+([\d.]+)/.exec(value);
      if (!oklch) continue;
      const [chroma, hue] = [Number(oklch[1]), Number(oklch[2])];
      const at = `${theme} ${name}: ${value}`;
      if (SEMANTIC.includes(name.slice(2))) {
        assert.ok(chroma > 0 && (hue < 200 || hue > 260), `a state in the brand's blue. ${at}`);
        continue;
      }
      if (theme === "dark") {
        assert.equal(chroma, 0, `a hue in the dark. ${at}`);
        continue;
      }
      const brand = /^--(ink|select)/.test(name);
      assert.ok(chroma <= (brand ? 0.11 : 0.045), `too loud. ${at}`);
      assert.ok(chroma === 0 || (hue >= 210 && hue <= 245), `another hue. ${at}`);
    }
  }
});

test("the semantic states are all still declared", () => {
  for (const name of SEMANTIC) {
    assert.ok(light.has(`--${name}`), `--${name} went missing`);
  }
});

test("the page reads the saved theme before it paints", () => {
  const html = readFileSync(
    join(dirname(fileURLToPath(import.meta.url)), "..", "..", "index.html"),
    "utf8",
  );
  // The script runs before any module, so it cannot import the key.
  assert.ok(html.includes(`localStorage.getItem("${THEME_KEY}")`));
  assert.ok(html.indexOf("<script>") < html.indexOf("<body>"));
});
