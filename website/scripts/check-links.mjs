// Every link between two pages of the built site must lead to a page that
// exists, and to a heading of it when it names one. VitePress checks the page
// and not the heading.
//
// Run after `npm run build`, with `npm run check`.

import { readdirSync, readFileSync } from "node:fs";
import { join, sep } from "node:path";
import process from "node:process";

const DIST = "dist";
const BASE = "/frink/";

const pages = new Map();
for (const file of readdirSync(DIST, { recursive: true })) {
  if (!file.endsWith(".html") || file === "404.html") continue;
  const path = file.split(sep).join("/");
  const html = readFileSync(join(DIST, file), "utf8");
  pages.set(BASE + path.replace(/(^|\/)index\.html$/, "$1").replace(/\.html$/, ""), {
    html,
    ids: new Set([...html.matchAll(/ id="([^"]+)"/g)].map((m) => m[1])),
  });
}

const broken = new Set();
let links = 0;
for (const [from, { html }] of pages) {
  for (const [, href] of html.matchAll(/<a [^>]*href="([^"]+)"/g)) {
    if (!href.startsWith("#") && !href.startsWith(BASE)) continue;
    links += 1;
    const [path, hash] = href.replaceAll("&amp;", "&").split("#");
    const page = pages.get(path || from);
    if (!page || (hash && !page.ids.has(decodeURIComponent(hash)))) {
      broken.add(`${from} -> ${href}`);
    }
  }
}

if (pages.size === 0 || links === 0) {
  console.error("nothing to check: run `npm run build` first");
  process.exit(1);
}
if (broken.size > 0) {
  console.error([...broken].join("\n"));
  process.exit(1);
}
console.log(`${links} links between ${pages.size} pages lead somewhere.`);
