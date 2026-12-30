# Frink Studio

The web frontend for `frink-server`: Chat, Models, Activity, Coding agents, Connect, Settings.
It knows no model by name: what it offers for one (images, think levels, tool
calls, the context) is what the server reports for it.

It is a **standalone app**. `frink-server` serves the HTTP API and
nothing else, `GET /` on it is a 404, and this app reaches that API the
same way an editor would. That rule earns its keep. Every screen here
goes through the public API, so the API cannot rot without a screen
breaking first and showing you.

## Screens

Captured in the dark theme at 2160 by 1350 from a real `frink-server` on Apple Metal,
serving Gemma 4 E2B Q4_0, and DeepSeek-V4-Flash where its experts are shown. Nothing is mocked; the timings
under each answer are the server's own usage numbers.

**Chat.** The layout is llama.cpp's web UI's: the logo opens the
sidebar, and everything about a message is in its box. `+` adds images (for a
model that reads them), PDFs and text files, as a paste or a drop does; it also
has the tools, a system message for this chat, and the way to the samplers. On
the right are the context ring, the model, and the think level of a model that
has more than one. The server's timings are under every answer. **Create an
image** in `+` asks the image server for a picture instead, and so does `/image`
before the prompt. The box then has the way back to the chat, the size and the
quality: a number of steps for stable-diffusion.cpp, OpenAI's `quality` for any
other server, and nothing where the server has a fixed schedule.

Code is highlighted, by a highlighter that is loaded with the first block that
needs it. A single newline is a line break, and right-to-left text runs that way.
A pasted text over 3,000 characters is added as a file. What is typed and not
sent stays with its chat, files included until the page is reloaded.

Under an answer is the model that wrote it, and beside Regenerate a menu that
loads another model and answers again. The ring in the message box is how much of the
context the chat fills. A chat can have a system prompt of its own, which is kept
with its answers. A `/` lists the commands. `/ui/chat?q=text` fills the message box
and sends nothing.

Before the first word of an answer, a prompt of 1,000 tokens or more, or any that
takes more than a few seconds, shows how many
are being read and for how long, and how far it is where the server reports steps. While the answer
is written its speed is under it.

The grid button at the top right opens **Experts at work** beside the chat, for a
mixture-of-experts model: which experts each layer uses, live, and where the model is
held. `/ui/experts` is the same view as a page. It reads `GET /admin/experts?stream=true`,
and only while it is open and the page is visible. The grid is a canvas, drawn only
while a square is lit or fading; with `prefers-reduced-motion` nothing lights up and only the greys change.

<img src="../docs/assets/studio-experts.webp" alt="Experts at work" width="100%" />

While a model thinks, **Answer now** ends the thought and has it answer.

A message written while an answer is running waits above the box and goes out when
the answer is done; Stop holds it until you press Send. An answer goes on while you
are in another chat or on another screen, and stops when the page is closed.
`/compact` has the model summarise the chat: from then on it is sent the summary, the
last two exchanges and what follows. Settings can have it done by itself when an
answer leaves the context four fifths full. With too little room left, the
middle of the longest messages is left out of what the summary is written from. Nothing is deleted, and deleting the summary
sends the whole chat again.

The menu beside "Recent conversations" exports all of them or the ones you tick, as one file of
JSON lines, imports such a file, and deletes. The lines are the ones llama-server's
web UI writes, so chats move either way; its ZIP and older JSON files are read
too. Sound, video and tool calls are left out. A chat can be forked at any answer.

A chat can be pinned, archived or put in a group from its menu. The search box
looks in names and in messages. A message can be deleted, with everything after
it. These need a `frink-server` of the same version or later.

Both sides of a chat can be edited. **Save** keeps what was said after the edited
turn and does not ask the model; **Send**, on a question, asks again. Either way
the old wording stays as the version before. **Continue** makes the model write on
from the end of the last answer, an edited one too.

A PDF is sent as its text. A scan has none, so its pages go as images, at most
10; Settings sends every PDF that way. An SVG goes as an image to a model that
reads them, and as its source to one that does not. **Take a photo** in the `+` menu uses
the camera. An opened image has arrows to the chat's other ones.

A Mermaid or SVG block in an answer is drawn, with its code one press away. The
drawing is an `<img>`: no script in it runs, and it fetches nothing.

The samplers start from llama.cpp's `top_k` 40 and `min_p` 0.05, which are
always sent: the API applies neither when a request leaves it out, and at a high
temperature the answer is then noise. The settings go back to the defaults when
the model changes; the system prompt stays.

<img src="../docs/assets/studio-chat.webp" alt="Chat" width="100%" />

**Models.** *Your models* are the ones the server can see, the loaded one first and
those that read images named. Press a name for its details, and to delete its files. A star puts a model
first in the chat's menu and the eye takes it out; both are kept in this browser.

*Explore* lists models on Hugging Face, asked for by the browser and only while the
page is open. The picks are the largest of the popular ones that this server has an
engine for and room for (`GET /admin/host`). The best build is the finest that fits,
up to 8 bits. A speed is an estimate from the fastest answers this machine has given:
the bytes read per second on the model nearest in size, over the bytes a token reads.
Without an answer there is none. A build in several files, or in a folder of its repo,
is one download; one with a part missing is not listed.

<img src="../docs/assets/studio-models.webp" alt="Models" width="100%" />

**Activity.** Every request this process served, keyed by the request
id the response carried, with the counters and sparklines above it.

<img src="../docs/assets/studio-activity.webp" alt="Activity" width="100%" />

**Coding agents.** Agents the server runs in a project's folder (`--agent-dir`), at
`/ui/sessions` and `/ui/sessions/<id>`. The page and its rules are under
[Agent sessions](#agent-sessions) below.

**Connect.** The base URL and key this app uses, the `frink start` commands, the settings that point
Claude Code, Codex, OpenCode and other tools at this server, and snippets for
curl and the OpenAI SDK, all filled in from the model the server reports right
now. The image server's address is set here too.

<img src="../docs/assets/studio-connect.webp" alt="Connect" width="100%" />

**Settings.** A window over the page, from the sidebar or ⌘ and comma, at
`#settings` of any address. The sun or moon beside it changes the theme;
following the system again is in Settings. Every sampler the server takes, under the name the request uses,
with the server's own value shown until one is set; the system prompt; whether
Enter sends; custom request fields; your own CSS. It is kept in the browser. Export
writes a file without server addresses and API keys.

## Working on it

```bash
npm install

# Terminal 1, the real backend, no UI flag, nothing special
cargo run -p frink-server -- -m models/some-model.gguf

# Terminal 2, Vite on :5173
npm run dev
```

`npm run dev` talks to a real `frink-server`, not a mock. Point it
somewhere other than `127.0.0.1:8383` with `FRINK_BACKEND`:

```bash
FRINK_BACKEND=http://127.0.0.1:9001 npm run dev
```

`frink-server` generates no pictures. For **Create an image**, run any
server that has OpenAI's `/v1/images/generations` and name it on Connect, or
preset it with `VITE_IMAGE_SERVER`. With stable-diffusion.cpp:

```bash
sd-server -m image-model.gguf --listen-port 8368 --cors-origins http://127.0.0.1:5173
VITE_IMAGE_SERVER=http://127.0.0.1:8368 npm run dev
```

A model in several files names each. Qwen-Image 2.1 Turbo, from
`Comfy-Org/Qwen-Image-2.1` (32 GB on disk and about as much memory; its
licence is non-commercial):

```bash
sd-server --diffusion-model qwen_image_2.1_turbo_bf16.safetensors \
  --llm qwen3vl_8b_bf16.safetensors --vae qwen_image_2.1_vae_bf16.safetensors \
  --sigmas qwen-image-2.1-turbo --steps 8 --cfg-scale 1 --sampling-method euler \
  --listen-port 8368 --cors-origins http://127.0.0.1:5173
```

On an M5 Max the int8 text encoder is reported to crash
(leejet/stable-diffusion.cpp issue 2567), so this uses the full one.

```bash
npm run typecheck   # tsc, no emit
npm run lint        # eslint
npm run licenses    # fails the build on any non-permissive dependency
npm test            # node's own test runner, no framework installed
npm run build       # -> dist/, gitignored
npm run check       # typecheck + lint + test
```

`npm test` runs `node --test` over `src/lib/*.test.ts` and `src/screens/sessions/*.test.ts`, node strips the
types itself, so there is no test framework in the dependency tree and
nothing for the licence check to weigh. It covers what a browser
cannot show you:

- the stream recovery paths in `lib/api.ts`, the half of SSE hardening
  that cannot be proven from the server: that a reconnect resumes from
  the last `id:` without repeating a token, that a lost replay window
  surfaces as a truncation error instead of a partial answer shown as a
  whole one, and that a non-resumable stream never tries to reconnect
  into a buffer that does not exist;
- the transcript sync's pure half in `lib/conversations.ts`, where
  getting "which nodes are new" wrong duplicates or drops a message;
- what may be attached and how it is sent (`lib/attachments.ts`,
  `lib/history-wire.ts`), which projector belongs to a model
  (`lib/model-files.ts`), the image server's requests and its failures
  (`lib/image-server.ts`), the exported file (`lib/export-chat.ts`), and that
  a stopped answer still says so after a reload (`lib/answer-stats.ts`);
- the entry rule in `lib/entry-state.ts` (below), where being too eager
  throws away the conversation you were in and being too lazy resurrects
  one for ever. Both failures are silent;
- the math pre-pass in `lib/math-delimiters.ts` (below), where a wrong
  rule either renders "$5 and $10" as a formula or rewrites a dollar
  inside a code block;
- the thought clock in `lib/thought.ts`: the words a duration turns
  into ("Thought for 15 seconds", "1 min 20 s"), that a running clock
  ticks from its stamp rather than freezing at the last delta, and
  that the duration is stored ONCE, as `reasoning_ms` beside
  `reasoning_content`, rather than twice -- once as that column and
  once inside the opaque `metadata` blob the server hands back
  byte-identical. This is the one client-side stopwatch in the app:
  every speed under an answer is the server's `usage`, but how long
  the model THOUGHT is the gap between the first reasoning delta and
  the first content delta, which `usage` does not measure and only the
  stream's consumer can;
- the code runner in `lib/run-code.ts`, `lib/sandbox-runtime.ts` and
  `lib/frame-runtime.ts`: which fences get a Run or Preview button,
  which code runs in a frame, the output cap and the figure limit,
  that a malformed message from the sandbox is dropped rather than
  rendered, and the JavaScript worker and the frame's script
  themselves, each evaluated in a `node:vm` context from the same
  source text the sandbox receives (below); and `lib/run-view.ts`:
  which blocks get Code / Preview tabs, when code folds behind Show
  code, and what the status line says and how it looks.

CI runs `npm run licenses`, `npm run typecheck`, `npm run lint` and
`npm run build`. It does not run `npm test`, so run `npm run check`
yourself before opening a PR that touches `lib/`.

`dist/` is **not committed**. Nothing built here ships inside a Rust
crate, so there is no artefact to keep in sync. Serve `dist/` with any
static file server, or bundle it into a desktop shell. Have it send
`Content-Security-Policy: frame-ancestors 'none'`, as `vite` and `vite preview` do, so that
no other page can show Studio inside itself.

Opened from this computer or over HTTPS, a built Studio registers a service
worker (`public/sw.js`), so the browser can install it as an app. The worker keeps
the page and the files under `/assets/`, always takes a newer page when the host has
one, and never touches a request to the API. The host has to serve `/sw.js`,
`/manifest.webmanifest` and the icons as they are.

## CORS, and how to not need it

The app and the server are two origins, so the browser's cross-origin
rules apply. Two answers are supported:

- **Development, and the default.** The dev server proxies `/v1`,
  `/admin`, `/health`, `/metrics`, `/props` and `/cache` to the backend. The
  browser sees one origin, no preflight happens, and no server
  configuration is needed. The app's API base URL stays empty and every
  request goes out as a same-origin path.
- **A different origin.** Set the API base URL on the **Connect**
  screen (or `VITE_FRINK_BASE_URL` at build time), and start the server
  with `FRINK_CORS_ORIGINS` set to **this app's exact origin**. A `*`
  wildcard is a startup error, enforced in
  `crates/frink-server/src/security.rs`, because a wildcard beside a
  bearer token is a credential-leak shape.

The Connect screen also holds the `FRINK_API_KEY` bearer token, stored
in `localStorage` and sent as an `Authorization` header, never in a
URL.

## Stack

React 19 · Vite · Tailwind v4 · Radix UI primitives (the shadcn/ui
foundation) · `@assistant-ui/react` for the chat transcript ·
TanStack Table for the Activity log · KaTeX for math · lucide-react
icons. Every runtime dependency is MIT / Apache-2.0 / ISC / BSD, see
[`docs/THIRD_PARTY_NOTICES.md`](../docs/THIRD_PARTY_NOTICES.md), and
`npm run licenses` enforces it in CI. The bundle is distributed, so a
copyleft dependency is not a lockfile detail.

## Layout

```
src/
  main.tsx              router: /, /ui and /ui/<screen> all resolve here
  index.css             design tokens + Tailwind theme (one light block, one
                        dark, picked by data-theme on the root)
  lib/api.ts            the ONLY place that talks HTTP
  lib/api.test.ts       stream recovery, against a stubbed fetch
  lib/entry-state.ts    what Chat opens with, and why
  lib/attachments.ts    images and text files: limits, storage, wire form
  lib/model-files.ts    a model's projector, what to call the served model
  lib/image-server.ts   the separate server that makes pictures
  lib/answer-stats.ts   how an answer ended, and its timings
  lib/theme.ts          light, dark or the system's
  lib/math-delimiters   \[ \] and \( \) to dollars, prose dollars escaped
  lib/think-gears.ts    the think level: /v1/models gears to request kwargs
  lib/use-tab-activity  the heartbeat that measures "away"
  lib/experts.ts        the experts view: counts, light, layout, wording
  lib/experts-feed.ts   its stream: when to connect, retry and stop
  lib/format.ts         "unknown" is an em dash, never a zero
  lib/run-code.ts       runnable fences, output cap, sandbox protocol
  lib/run-view.ts       a runnable block's layout: tabs, folding, status
  lib/sandbox-runtime   what runs inside the code sandbox, as source text
  lib/frame-runtime     what runs inside a visible code frame, likewise
  components/           app shell, server status, shadcn-style primitives
  screens/chat/         composer, model menu, assistant-ui runtime, markdown, math, thread, the
                        Run button (run-code-block) and the sandbox
                        iframes (code-sandbox, loaded on first Run)
  components/experts/   the grid of experts and where the model is
  lib/event-line.ts     a stream of server-sent events, read until it is silent
  lib/agent-secret.ts   the secret of the agents' link: taken, kept, dropped
  lib/agent-sessions.ts the agents' routes, and whether the server has them
  lib/agent-transcript  a session's events to its conversation and open questions
  lib/session-feed.ts   one session's stream: catching up, trying again
  lib/agent-ask.ts      everything a question's card has to show
  lib/line-diff.ts      two texts compared by lines, and what is folded
  lib/press-guard.ts    which presses on a card count
  lib/read-to-end.ts    whether the end of a card has been in view
  lib/link-target.ts    where a link goes when its text says another address
  screens/sessions/     the list, the conversation, the card
  screens/{models,activity,connect,experts,sessions}.tsx
```

## The look, in four rules

They are written at the top of `src/index.css`, because a rule nobody can
quote is a rule that drifts. Three of them are asserted by
`lib/theme.test.ts` rather than promised.

- **Colour.** Greys, in both themes. `ok`, `warn` and `err` name states and
  nothing else in the chrome is green, amber or red; `live` is the experts in use; the words of a code block
  have GitHub's colours. The test fails if a grey grows a hue.
- **Emphasis.** Four levers, loudest first: a solid **ink** fill (`--ink`,
  near-black in light and near-white in dark) for the one primary action in a view; **weight** for a selected
  row or a label; **surface** behind a hairline for grouping; and the
  **contrast** ramp `fg` / `muted` / `faint` for rank inside a block.
- **Type.** One seven-step scale — `2xs` 11, `xs` 12, `sm` 14, `base` 15,
  `lg` 17, `xl` 20, `2xl` 28, plus `code` 13 — and no arbitrary sizes in
  components.
- **Elevation.** Borders separate; shadows only float. One shadow token,
  `--shadow-pop`, for popovers, the sidebar and the message box.

The mark is a body-centred cubic cell, which is the structure of α-iron.
Its geometry lives in `lib/logo-geometry.ts` and is drawn twice — by
`components/logo.tsx` in `currentColor`, and by `public/favicon.svg`,
which needs a colour of its own because a favicon cannot inherit one.
`lib/logo-geometry.test.ts` reads the favicon off disk and holds the two
to the same path strings.

## Where you land, and what it opens

**The URL says which conversation you are in.** `/ui/chat` is a new
chat, `/ui/chat/<id>` is that conversation, and `/` and `/ui` redirect to
the first of those. That is what every chat UI of this shape does, and it
is what makes the base URL a predictable entry point instead of "whatever
was open last" — which is what this app used to do, from any path, after
any amount of time, by opening the newest conversation it could find.

The id is stamped into the URL by the first message, with `replace`, so
Back leaves Chat rather than walking into the empty version of the
conversation you are looking at. Opening one from the picker and starting
a new chat are pushes, so Back undoes them.

**A tab that has been away comes back to a new chat.** The window is
`RESUME_WINDOW_MS` in `lib/entry-state.ts`, thirty minutes, and it is
measured rather than assumed: a heartbeat stamps `sessionStorage` only
while the document is visible, so a hidden tab, a closed lid and a
sleeping machine accumulate away-time and a tab you are sitting in front
of never does. `sessionStorage`, not `localStorage`, is the whole trick —
it is per tab and dies with the tab, so a reload of a tab that was away
all night still reads as away, while a fresh tab opened on a deep link
has no record at all and the link is simply honoured.

Two things keep this from being a rule that loses work. It never fires
over a running generation or a half-typed message. And when it does fire
it says so, in the number, and offers the conversation back in one click.
No other chat UI does this at all — the research behind it found not one
product with a staleness rule — so it is deliberately narrow, announced
and undoable rather than silent.

Local mode (a server with no `/v1/conversations`) has no ids to put in a
URL, so it asks the same function with the one slot it has and its own
saved-at stamp. One rule, two callers.

## Choosing a model

The model in the message box, shown there by name and size, opens a window where the answering one is chosen. A model
is called by its file name there, on Models and in exports, since the name
inside a file is sometimes a hash. **Models** can load one too, beside what
the menu has no room for: size, state, downloads and `Unload`. Both send the
same request (`loadBody` in `lib/model-files.ts`), so a model gets its
projector from either: the mmproj whose name is the model's, less the
quantisation. A projector, or a GGUF that holds no text model, has no Load.

The image server's model is listed under **Creates images**. Picking it is the
**Image** switch, and picking a chat model turns that off. It is not in
**Models**: `frink-server` neither loads nor sees it.

The sidebar's last row is **server status**, not a model picker. It
never names a backend: `/health` says which backends are *available*, never
which one is running, so "on Metal" there would be invented.

## Streams that survive a proxy

Chat asks for a resumable stream (`stream_resumable: true`), so every
event carries an `id:` and the server keeps a replay buffer. Three
consequences, all deliberate:

- A connection that dies mid-answer is **reconnected** with
  `Last-Event-ID`, continuing rather than restarting. The banner says so;
  a reconnect that silently replaced the original connection would leave
  the user watching an indicator that stopped meaning anything.
- A stream that goes quiet for 45 s while the socket stays open is the
  signature of a proxy buffering `text/event-stream`. A second SSE
  connection would go through the same proxy, so that case **skips
  straight to polling** `GET /v1/stream/{id}/poll`, a short JSON
  response nothing can hold back.
- A resumable request is **not cancelled by its socket closing**. That
  is the point of asking for one, and it means `POST /v1/cancel` is the
  only stop path. This app already sends it on Stop, on New chat, on
  leaving the screen, and on `pagehide` with `keepalive`, which is
  exactly the set of cases the socket close was standing in for. If you
  ever remove one of those, remove `stream_resumable` in the same
  change.

Nothing here ever presents a partial answer as a finished one: if the
reconnect and the poll both fail, or the replay window has moved past
where the client stopped, it surfaces as a truncation error.

## A cut-off answer says so, and can be continued

`max_tokens` defaults to **no cap**: the request carries none, and the
server bounds the answer by the context window alone, which is
llama.cpp's `n_predict: -1` and its own web UI's default. It used to be
512, and a reasoning model spends more than that thinking on an ordinary
question, so the budget ran out inside the thought, the server correctly
answered `finish_reason: "length"` with no content, and the transcript
showed a Thinking block and then nothing. A saved 512 from that default
is dropped on load; any other saved value is kept as the choice it was.

A `length` finish now renders as a cut-off under the message, with the
token count, and a **Continue** button. Continue is assistant-ui's own
regenerate carrying the partial parts in its run config: the adapter
sends the cut-off turn back as the trailing assistant message with
`continue_final_message: true` (llama.cpp's field), seeds the new message
with what was already there, and the server renders the turn as one
still being written, thought re-opened, so the model carries on rather
than starting over. The cut-off version stays as the previous branch.

## Math in answers

Answers render LaTeX with KaTeX (`remark-math` + `rehype-katex`). The
stylesheet and fonts are bundled from the `katex` package by Vite;
nothing is loaded from a CDN. Before parsing, `lib/math-delimiters.ts`
rewrites what models actually emit into the two forms remark-math
reads:

| Written | Rendered as |
|---|---|
| `$$...$$` opening a line, or on its own lines | display (block), prose after the closer moves below it |
| `$$...$$` mid-line | inline |
| `\[...\]` | as `$$...$$` |
| `\(...\)` and `$...$` | inline |

A single `$` is math only under Pandoc's rule: the opener is not
followed by a space, the closer is not preceded by a space or followed
by a digit, and the pair stays inside one paragraph. Every other `$` is
escaped, so "costs $5 and $10" and "$5-$10" stay prose. Fenced code and
inline code spans pass through unchanged, and so does `\$`.

While a stream is mid-formula, the opener has no closer yet; it is shown
as typed until the closer arrives, never as a KaTeX error. A formula
KaTeX cannot parse renders as its source in the text colour. KaTeX runs
with `trust: false`, `strict: "ignore"` and a `maxSize` cap on
user-specified dimensions (`screens/chat/math.ts`).

The thinking block is not markdown (see `screens/chat/reasoning.tsx`),
so math in a model's reasoning shows as its LaTeX source.

KaTeX adds about 280 kB of JavaScript (83 kB gzipped) and 29 kB of CSS
to the bundle, plus its fonts in three formats (1.1 MB on disk); a
browser fetches only the woff2 files for the glyph sets a formula uses.

Known edge: prose that escapes square brackets, `\[1\]`, renders the
1 as display math. That is the price of supporting `\[...\]`.

## Running code from an answer

A fenced block tagged `js`, `javascript` or `mjs`, or `py`, `python` or
`python3`, has a **Run** button, and one tagged `html` or `htm` a
**Preview** button. Nothing runs until it is pressed, and it runs in
this browser, never on the server. The output appears under the block:
the page the code drew, if any, then stdout, stderr in red, figures,
the value of the last expression after `⇒` (a JavaScript completion
value, or a Python `repr`), and the error if there was one, as a
traceback trimmed to the cell's own frames. **Stop** ends a run,
**Run again** starts a fresh one, and the cross clears the panel.

The block is one card (`screens/chat/run-code-block.tsx`, with the
layout rules in `lib/run-view.ts`): the header holds the language and
Copy; the **run bar** sits right under the code, so the button and the
output it produces are in one place. The bar holds Run (or Preview,
Stop, Run again), a status line (a spinner while loading or running,
"Finished in N ms", or the failure or time limit in red), Expand and
the cross.

- **Code / Preview tabs.** A block whose run is a frame (HTML, or
  JavaScript that names the page) gets two tabs in its header once it
  has run, and the run switches to Preview. Arrow keys, Home and End
  move between them. Switching only hides one panel, so the frame keeps
  running behind the Code tab.
- **Folded code.** When a run drew a figure and the code is longer than
  12 lines (`COLLAPSE_LINES`), the code folds to its first lines behind
  **Show code**, and the bar offers **Hide code** after. A reader's
  choice holds until the panel is cleared.
- **Expand.** A run with a frame or a figure has an Expand button. The
  output panel is lifted into the browser's top layer (the Popover
  API; without it, the same panel is fixed over the page) and fills the
  window; Esc or Close puts it back, and focus returns to Expand. The
  panel is never moved in the document, because a moved iframe reloads
  and its run would end: the frame keeps its sandbox, state and
  animation, and only its viewport grows. A canvas the code sized once
  at start keeps that size, so the enlarged panel has its own Run again
  to redraw at the new size. Esc pressed while focus is inside the
  frame stays in the frame (it is another document), so Close is
  always shown. Figures scale up to the panel.
- **No "open in a new tab".** A new tab would need a URL for the page:
  a `blob:` URL has this app's origin, so the code would reach the API
  key and conversations, and a top-level `data:` URL is blocked by
  browsers. A CSP `sandbox` directive cannot be set from a `<meta>`
  tag either, so there is no way to open the page outside its frame
  without weakening it. Expand is the large view instead.

Code runs in one of two places, and `runTarget` (`lib/run-code.ts`)
picks which:

- **A worker** for Python, and for JavaScript that never names the
  page. A worker has no DOM, so this is pure computation, and Stop or
  the timeout terminates it whatever it is doing.
- **A visible frame** for HTML, and for JavaScript whose text names a
  page-only global (`document`, `window`, `requestAnimationFrame`,
  `customElements`, `getComputedStyle`, `HTML...Element`,
  `SVG...Element`, `Image` or `Audio`). The code runs on the frame's
  own main thread, so `document.createElement("canvas")` works and the
  canvas is the output. The frame is a white page under the block,
  sized to its document and at most 480 px tall (`FRAME_MAX_HEIGHT`),
  scrolling past that. An HTML block is the frame's document; a
  JavaScript block runs once the frame's empty body exists. The run is
  done when the JavaScript returned (and its promise settled) or the
  HTML page fired `load`; the frame stays live after that, so an
  animation keeps running and a timer or a click can still print.
  Stop, the timeout, the cross and Run again remove the frame, which is
  the only way to stop code on its thread.

The rule is textual and errs toward the frame: a frame runs pure code
just as well, and a word like `window` in a comment only means the code
runs there.

**Python figures.** Pyodide's own matplotlib backend draws into the
page's DOM, which a worker does not have, so `plt.show()` used to fail
with `window is not defined`. The Python worker sets `MPLBACKEND` to a
backend of its own (`PY_PRELUDE` in `lib/sandbox-runtime.ts`): Agg's
canvas, and a `show` that renders every open figure to PNG and shows it
in the output, in order with the text. Figures still open when a cell
ends are shown too, as a notebook does. `savefig` is plain Agg, so
saving to a `BytesIO` works. A run shows at most 16 figures
(`MAX_IMAGES`), each at most 3 MiB, and the page accepts an image only
as base64 that starts with the PNG signature (`isPngBase64`).

A run is limited to **10 seconds** once the code starts
(`RUN_TIMEOUT_MS`; for a frame, from when the frame is created, because
code stuck on the frame's thread cannot say it started) and **64 K characters** of output across all
streams (`OUTPUT_CAP_CHARS`), both in `lib/run-code.ts`. Loading has
its own, longer limit, two minutes, because the first Python run
downloads the interpreter. The cap is enforced twice, by the worker
before it posts and by the page on what it receives, with one function
(`takeWithin`) shipped to both.

### The sandbox

Model output is untrusted, so the code runs behind three walls:

1. **An opaque origin.** Every iframe code runs in is
   `<iframe sandbox="allow-scripts">`: the hidden one that starts
   workers, created on the first worker run and shared by every block
   after it, and each visible frame. Without `allow-same-origin` the
   origin is `null`, so code cannot read this
   app's DOM, `localStorage` (the API key, the conversations), cookies
   or IndexedDB, cannot navigate the app, and cannot open popups or
   submit forms. It talks to the page only by `postMessage`, and the
   page accepts a message only from the window of an iframe it created
   and still holds, only with origin `null`, and only after
   `parseSandboxEvent` has checked its shape: nothing it says becomes
   markup. A frame's reported height is clamped, and a figure is shown
   only from a checked `data:image/png` URL in an `<img>`.
2. **A Content-Security-Policy** in the iframe's document, inherited by
   its `blob:` workers: `default-src 'none'`, and `connect-src` limited
   to Pyodide's pinned directory. Code cannot call the frink API (which
   would carry no key anyway, being cross-origin from `null`), cannot
   post what it computed anywhere else, cannot open a WebSocket, and
   cannot `import()` or `importScripts` a URL from anywhere else. A
   visible frame's policy (`frameCsp` in `lib/frame-runtime.ts`) has no
   `connect-src` at all: no fetch, no socket, and images, media and
   fonts only from `data:` or `blob:`, so an HTML page that loads a
   library from a CDN gets an error rather than the library. If a frame
   navigates (a link, `location = ...`), the page it would show no
   longer carries that policy, so a second `load` event removes it.
3. **A Web Worker per run, or a frame of its own.** The hidden
   iframe's own script only starts workers and relays their messages,
   so Stop or the timeout is `worker.terminate()`. A visible frame runs
   the code on its own thread, and Stop or the timeout removes the
   frame. Chrome puts a sandboxed frame in a process of its own, so a
   `while (true) {}` there leaves the app responsive and the timeout
   removes the frame on time (checked in Chrome). JavaScript gets a new worker
   each run. Python gets a new interpreter each run too: the next one is
   loaded in the background as a spare, never used before, so one run
   cannot leave state, or a patched `print`, for the next.

What it does **not** protect against:

- **Wasting your machine.** Ten seconds of a busy CPU core, a few
  hundred MB of memory before the browser kills the worker, and a flood
  of messages until the cap is reached are all possible. The timeout
  and Stop end them. A frame whose code has finished keeps running
  what it scheduled (an animation, an interval) until the cross or Run
  again removes it.
- **A frame in a browser that shares its process.** A browser that
  runs a sandboxed frame on the app's own thread lets a busy loop in a
  frame freeze the app until the browser offers to stop the script;
  the app's own timeout cannot fire meanwhile. Only Chrome was tested.
- **A frame's request before it is removed.** A frame that navigates
  is removed at the new page's `load`, after the request was made. It
  has nothing of this app's to put in one.
- **Misleading output.** The code decides what it prints. A block can
  print "all tests passed" without testing anything.
- **Its own text.** The sandbox protects this app from the code, not
  you from advice. Running a block that the answer says will, for
  example, contact a service tells you nothing about that service.
- **A browser bug** in sandboxed iframes, CSP or workers. The design
  leans on those features working as specified.
- **Requests to Pyodide's CDN directory** are allowed, so code can make
  a request there; it has nothing of this app's to put in it.

### Tools the model calls

`screens/chat/tool-runs.ts` runs what a model calls, and `runtime.ts` loops: a
stream that ends in `tool_calls` runs them one after another, sends the results
and asks again, `MOST_ROUNDS` times at most. The rounds stay with the answer, in
`metadata.custom.steps` (`lib/tools.ts`), and go back as `assistant` and `tool`
messages.

- A call runs only if the request offered that tool, and code only after the
  reader pressed Run once, or Always run before. That choice is in
  `lib/tool-choice.ts`, not in the settings file: importing one allows nothing.
- Code goes through the same sandbox as the Run button, in its worker. Code that
  names the page is refused, since nobody would see what it draws.
- MCP servers (`lib/mcp.ts`, `lib/mcp-servers.ts`) are reached from the browser
  over Streamable HTTP, tools only. A call runs from the list its request had, so
  a server that changes its tools cannot take the name of one that was allowed.
  "Always" is remembered by the server's address. A redirect is refused, a key is
  sent to its own address only and never over plain `http://` to another machine,
  and what a server asks of the client is refused, but for a ping. The servers and
  their keys are not in an exported settings file.
- Not here yet: signing in to an MCP server (OAuth), its prompts and resources,
  servers without CORS or over stdio, and tools that run on the frink server.

### Where Pyodide comes from

Python is [Pyodide](https://pyodide.org) `314.0.8` (CPython 3.14 in
WebAssembly), fetched by the Python worker from jsDelivr
(`https://cdn.jsdelivr.net/pyodide/v314.0.8/full/`) the first time
Python runs, about 13 MB, and cached by the browser after that. It is
**not** an npm dependency and not in `dist/`: the core files alone are
about 13 MB, which would multiply the app's size for a feature most
sessions never use, and Pyodide is MPL-2.0 with the CPython
distribution and its own package set inside, so shipping it would make
this app a redistributor of all of that. Fetched at runtime by the
user's browser, it is used, not distributed.

It is pinned by hash, not by trust in the CDN. The five core files
(`pyodide.mjs`, `pyodide.asm.mjs`, `pyodide.asm.wasm`,
`python_stdlib.zip`, `pyodide-lock.json`) carry sha384
subresource-integrity hashes in `PYODIDE_INTEGRITY`
(`lib/sandbox-runtime.ts`). The two JavaScript files are fetched with
`integrity` and imported from a `blob:` of the verified bytes; the
others go through a `fetch` wrapper that adds their hash. A file that
does not match fails the load at once, naming the file. Packages an
import pulls in (`import numpy` loads numpy before the cell runs) are
checked by Pyodide against the sha256 in the pinned lock file.

**Offline, or no third-party CDN.** The hashes match the
`pyodide@314.0.8` npm tarball byte for byte, so a self-hosted copy of
that tarball's files works with them unchanged. Build with

```bash
VITE_FRINK_PYODIDE_URL=https://static.example/pyodide/v314.0.8/ npm run build
```

and serve that directory with `Access-Control-Allow-Origin: *` (the
sandbox's origin is `null`, so it fetches cross-origin). The npm
tarball holds the interpreter and the standard library but no extra
packages, so `import numpy` needs those wheels next to it. A value that
is not a plain http(s) directory URL makes Python runs fail with an
error naming the variable rather than loosening the policy. Changing
the Pyodide version means changing `PYODIDE_VERSION` and all five
hashes together; `lib/sandbox-runtime.test.ts` checks that each file
has one.

Pyodide 314 refuses to start in a classic worker, and Chrome refuses a
module worker whose script is a `blob:` minted by an opaque origin. The
Python worker is therefore classic, imports `pyodide.asm.mjs` itself
(dynamic `import()` works in a classic worker) and hands it to
`loadPyodide` as `createPyodideModule`, and hides `importScripts`,
which is how Pyodide tells the two kinds apart. `input()` raises
`OSError` rather than blocking.

## Agent sessions

[The reference](../docs/reference/agent-sessions.md) has the server's side and what a
reader is told. For whoever changes the page:

- **The secret** is read by `takeAgentSecret` before the router exists, and again on
  `popstate`, since a link opened over the page changes only the fragment. Requests get it
  as a header, in `lib/agent-sessions.ts` and nowhere else, and not when the API is on
  another machine or Studio is in a frame. Such a request follows no redirect. The page
  cannot see past the proxy in `vite.config.ts`, which drops the header itself when
  `FRINK_BACKEND` is not on this machine. The secret is no prop, no state, and in no message.
- **What is to be judged** (a command, a path, a changed line) has the class `exact`. The
  class goes on the element that holds the text, since a block inside it would not inherit
  `unicode-bidi`. Such text is never shortened without a count and a way to the rest, and
  is never markdown.
- **The card** stands over the message box and not in the conversation, where text that
  arrives would move it. Its buttons go through `useSettledPresses`, which counts from the
  time of the event and not of its handler. Notes stay out of the box that scrolls, and Yes
  is off until `readOn` says that the box, and the notes' own if they are long, was read.
  Under 600 pixels of height (`low:`) the boxes do not scroll and the card does, so that
  there is one thing to scroll; its foot with the buttons is sticky at every height.
- **What an agent says** goes through `QuietMarkdown`: the chat's renderer without
  pictures, drawings and Run. An agent has read files nobody chose to send, and the address
  of a picture would carry them out without a question.
- **Streams.** A browser has six connections to a server for all tabs together. A visible
  tab follows its session. Out of sight, one tab for each session does, by a Web Lock, and
  only while the agent is at work: a question that no page hears of is a no after 30
  seconds. `pagehide` closes the stream, or a page kept for the Back button would count as
  someone who is there.
- **A server that was killed** leaves a history with a question open. `heldTo` ends the
  session when the list, asked for later than the last event, says that it ended.

To try it, the server's stderr has to be a terminal, and the link names port 5173. For
another port start the server with `--cors-origins` and that address.

## Think level

For a thinking model the message box has a **think level** behind the light
bulb, one line per gear. The gears are the server's, never a list in this app:
`/v1/models` states, per checkpoint, `supported_reasoning_efforts`
(least thinking first: `["off", "on"]` for Qwen3, `["off", "on", "max"]`
for DeepSeek-V4, only the effort levels the template renders
distinctly), `default_reasoning_effort`, and
`reasoning_effort_kwargs`, the exact `chat_template_kwargs` object that
selects each gear. A model with none of those fields gets no control.
`lib/think-gears.ts` reads them, and the CLI's `/think` reads the same.
When `thinking_off_switch` is `false` the template has no switch that
turns thinking off, and the `none` line's tooltip says it is the
lowest effort and the model may still think at it (Inkling 2).

The request carries the picked gear's advertised object, verbatim, as
`chat_template_kwargs`, and no top-level `reasoning_effort`. That is the
server's client contract. A top-level `reasoning_effort` would win over
an effort in `chat_template_kwargs`, as in llama.cpp, so the app never
sends one beside the gear's object. The
default gear sends **nothing**: a user who never touches the control
sends the request this app sent before it had one, and the server's own
default, which an operator can move with `-rea` or
`--reasoning-effort`, is the one that applies. The server folds those
flags into the default it advertises, so the segment shown as the
default is the one a bare request gets.

The choice is kept per model id in `localStorage`
(`frink.studio.think.v1`), beside the sampling settings. Only a
non-default gear is stored; picking the default forgets the entry, and
a stored gear the model no longer offers falls back to the default
rather than being sent. A model whose bare render is none of its gears
(Hy3, Solar-Open) has no `default_reasoning_effort`: no segment is
selected until the user picks one, and until then nothing is sent.

## Four things not to undo

- **No client stopwatch.** Every number under an answer comes from the
  server's `usage` block. assistant-ui offers a `useMessageTiming()`
  that measures the stream in the browser. It is deliberately unused. It
  has no way to separate prefill from decode, so it reads a 50 tok/s
  model as 5 on a long prompt.
- **Model output never becomes markup.** `react-markdown` builds a React
  element tree and has no raw-HTML path unless `rehype-raw` is added to
  the pipeline. Do not add it. A lint rule fails the build on
  `innerHTML` and `dangerouslySetInnerHTML`, so nobody has to remember
  the rule. Math is the one place HTML is generated, and KaTeX
  generates it from its own parse of the formula with `trust: false`
  (`screens/chat/math.ts`), so `\href`, `\url` and `\htmlClass` render
  as their source rather than as a link or an attribute.
- **`duration_ms` and `decode_ms` are never combined.** Duration carries
  queue wait and prefill, so the `tok/s` column divides by `decode_ms`
  alone. Nothing here computes a download rate either. The server's
  estimator reports `null` until it is confident, and that null renders
  as words rather than a number.
- **The code sandbox keeps its opaque origin.** `allow-same-origin` on
  any iframe code runs in, a `connect-src` wider than Pyodide's
  directory (none at all in a visible frame), or model code run on the
  page's own thread would each hand an answer's code this app's key
  and conversations. `SANDBOX_FLAGS` and the policies are asserted by
  `lib/sandbox-runtime.test.ts` and `lib/frame-runtime.test.ts`. The "Finished in" under a
  run is the one other client-side clock: it times the code, never the
  model.
