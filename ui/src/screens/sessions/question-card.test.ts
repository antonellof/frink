import assert from "node:assert/strict";
import { after, before, test } from "node:test";
import { createElement, type ComponentType } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer, type ViteDevServer } from "vite";
import type { AgentAsk } from "../../lib/agent-ask.ts";

// The card as it is first drawn, before anything has been measured.
let vite: ViteDevServer;
let html: string;

before(async () => {
  vite = await createServer({
    server: { middlewareMode: true, hmr: false, ws: false },
    appType: "custom",
    logLevel: "error",
    optimizeDeps: { noDiscovery: true },
  });
  const { QuestionCard } = (await vite.ssrLoadModule("/src/screens/sessions/question-card.tsx")) as {
    QuestionCard: ComponentType<Record<string, unknown>>;
  };
  const ask: AgentAsk = {
    ...{ id: "1", call: "c", tool: "write", kind: "write", input: "{}", notes: ["Know this first."] },
    ...{ path: "/p", content: "x\n", before: null, new_file: false },
  };
  const props = { session: "s", ask, askedAt: Date.now(), more: 0, answerWithin: 60_000, pageWithin: 30_000, isLost: false };
  html = renderToStaticMarkup(createElement(QuestionCard, props));
});
after(() => vite.close());

test("the notes stand over the box with the parts, and not in it", () => {
  const note = html.indexOf("Know this first.");
  const box = html.indexOf('aria-label="What it asks for"');
  assert.ok(note > 0 && box > 0 && note < box, `${note} ${box}`);
});

test("the buttons are in the foot, which stays in sight when the card scrolls", () => {
  const foot = html.match(/<footer class="([^"]*)">(.*)<\/footer>/);
  assert.match(foot?.[1] ?? "", /\bsticky bottom-0\b/);
  for (const button of [">No</button>", ">Yes, write it</button>"]) assert.ok(foot?.[2].includes(button), button);
});

test("yes starts off, and no does not", () => {
  const button = (text: string) => html.match(new RegExp(`<button[^>]*>${text}</button>`))?.[0] ?? "";
  assert.match(button("Yes, write it"), /aria-disabled="true"/);
  assert.match(button("Yes, write it"), /aria-describedby=/);
  assert.match(button("No"), /aria-disabled="false"/);
});
