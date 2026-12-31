# Frink Studio

A web page for the server: chat with a model, change it, and see what the server is
doing.

![A chat in Frink Studio](../assets/studio-chat.webp)

## Run it

Studio is a separate program in the repository and needs Node 20.19 or newer:

```bash
frink serve -m model.gguf          # in one terminal

git clone https://github.com/antonellof/frink   # in another
cd frink/ui
npm install
npm run dev
```

Open the address that Vite prints, usually `http://localhost:5173`. For a server
elsewhere, start it with `FRINK_BACKEND=http://host:port npm run dev`.

## Chat

The model that answers is chosen in the message box, and the ring beside it shows how
full its context is. Press the ring for the token counts and average speeds. `+` adds text files, and pictures when the model reads them; so
does a paste or a drop. The light bulb sets how long a model may
think first, and is grey for one that does not.
Answers show their speed, and your message how fast it was read; a long prompt shows how
far it has been read. Conversations are kept by the server. The logo opens the list of them, and the icon at its
top right closes it.

**Search**, or Cmd/Ctrl+K, opens a window over the page. It finds chats by name and by
what was said in them, the models on the server, settings and pages; a setting opens at
its place. The arrows and Enter are enough to use it, and Cmd/Ctrl+Enter opens a chat in
a tab. Before you type, it lists the newest chats.

What cannot be undone asks first, in a window of its own: deleting a chat, several or
all, deleting a message with what follows it, or leaving an edit you changed.

A second chat can be open in a **tab**: "Open in a new tab" in a chat's menu, or the
middle button or Cmd/Ctrl and a click on it. The tabs show over the chat once there are
two, and New chat then opens beside them. An answer goes on while another tab is shown,
and its tab turns and can stop it. The middle button or Cmd/Ctrl+Shift+X closes a tab;
the chat stays in the sidebar. Tabs are remembered by the browser.

Press an image, a diagram or an attached text file to open it: the wheel zooms and
dragging moves it. Drop a file of chats on the sidebar to import it; Studio lists
the chats in it first, to choose from.

Models carry their maker's icon. Hugging Face serves it, so it learns which makers'
models you have; "Icons of model makers" in Settings turns that off.

**Settings**, at the bottom of the sidebar, has the theme, the system prompt, the
samplers, and a file to move all of it to another browser. A dot marks what you
changed, and the arrow beside it takes the default back. The sun or moon beside it
changes between light and dark.

### Experts at work

![DeepSeek-V4-Flash answering, with its experts beside the chat](../assets/studio-experts.webp)

A mixture-of-experts model is made of many small networks, called experts, and uses a
few of them in each layer for each piece of text. The grid icon at the top right
opens a panel that shows them while the model answers: a row for each layer, a square
for each expert. A square lights up when its expert is used and fades; the grey under
it is how often it was used, in this answer or since the model was loaded. Point at a
square, or go through them with the arrow keys, for its numbers, or press "Show as a
table". The button beside Close opens the same view as a page, `/ui/experts`.

Over the grid is where the model is: what is on disk, what is held in memory, and what
the CPU and the GPU compute. When experts are
[streamed from disk](../CONFIG.md#expert-streaming) it has the room set aside for them, how
much is read from the file now, and a hollow square for an expert that is on disk only.
A half-full square is one being read ahead of its use.

Good to know:

- The counts are the whole server's. Two answers at once are counted together.
- A drafted token that was then rejected counts too: its experts did the work.
- An answer the server takes from its response cache lights nothing: the model did not
  run.
- What was used while nobody was looking may be missing from "since the model was
  loaded"; the panel says when it is.
- Nothing here says what an expert is good at.
- The system may answer a read of the file from its own cache, so the speed can be
  higher than the disk's.
- After a restart, memory fills with the experts used most before, ahead of any
  answer. The squares show each as it arrives; the reads and their speed count only
  what answers asked for.
- For a mapped file only the system knows which pages are in memory, so the panel does
  not claim it.
- The button is grey, with the reason in its tooltip, for a model without experts and
  for a server that is too old.

### Tools

**Tools** in the `+` menu chooses what the model may call. All are
off at first, and the model has to be one that can call tools.

- **Date and time** answers by itself.
- **Run JavaScript** and **Run Python** show you the code first. **Run once**
  runs it, **Always run** stops asking for that tool, and **Do not run** tells
  the model no. The Tools menu takes "always" back. Code runs in a sandbox in
  your browser, without the network or your files, for at most ten seconds.
- **Your own tools** are a JSON list in Settings. When the model calls one, you
  type or paste its result.

- **Tool servers (MCP)** are added on the Connect page, by address and with a key
  if they need one. Their tools show in the Tools menu, and a call asks first and
  names the server. What the model writes in a call goes to that server, and the
  model reads its answer, so add only servers you trust. The browser talks to the
  server itself: it has to speak MCP over HTTP and allow Studio's address (CORS).

- A tool server can have **prompts and resources** too. Its prompts are under `/` in
  the message box and in the `+` menu. One that has to be told something shows a small
  form, and its text goes into the box, where you can change it before you send it.
  `@` in the message box finds its resources: the one you pick is read and added like a
  file, under the server's name. A text over 256 KB is cut, and of a folder ten files
  are taken. Nothing is read before you pick it.

An answer can take up to 20 rounds of calls. The calls and their results are
saved with the chat.

## Models

![The Models screen](../assets/studio-models.webp)

**Your models** are the ones in the server's folder. Load one, or unload it to give
the memory back. Press its name for what is known of it, and to delete its files.
A model that is loaded cannot be deleted.

**Explore** searches Hugging Face, or takes a link to a model there. Each model shows
its size, whether it fits in the server's memory, and the best build for it. *Est.
tok/s* appears once a model has answered on this machine: it is judged by that speed
and the size of the file, so it is a rough guide. Press a model for its builds and
the description its publisher wrote. A build in several files is one download, listed
among your models when all of it is there. One that was cancelled goes on where it
stopped when you download it again; to give up on it, delete what ends in `.part` in the
server's folder. The search goes from your browser to
Hugging Face, which sees the words and nothing of your chats.

## Coding agents

Studio can be the window for a coding agent that works in a project's folder on this
computer, with the model that is loaded. It is off until you start the server with that
folder:

```bash
frink serve -m model.gguf --agent-dir ~/code/my-project
```

The server prints a link in its terminal. Open it: it leads to **Coding agents** and
carries a secret, so give it to nobody. It is new at each start of the server, and a tab
that was opened without it says so.

Choose the agent and the folder, and write what it should do. You then see what it says,
the tools it uses with their output, and each change to a file as a comparison of the
lines. It reads files in the folder by itself. For everything else a card asks you first
and shows all of the command, the path or the change. **Yes** works once you have
scrolled to its end: a command you allow runs as you, without a sandbox. There is no
"always". Without an answer it is no, after 10 minutes, or 30 seconds after you leave the
page; the card counts the time.

**Stop** ends the turn. A second press, or one between turns, ends the agent's program.
A message starts it again in the same conversation, also after the server was restarted.
Sessions stay in the list until you delete them.

[Agent sessions](../reference/agent-sessions.md) says what this protects from and what it
does not.

## Activity and Connect

Activity lists the requests this server has answered, from any client. Connect has
the command that opens each coding agent on the loaded model, ready to copy, the settings
for Claude Code, Codex, OpenCode and other tools, and ready-made code,
filled in with this server's address and model.

![The Connect screen](../assets/studio-connect.webp)

![The Activity screen](../assets/studio-activity.webp)

## Images

**Create an image** in the `+` menu, or `/image` before a prompt, asks another server for a picture, since Frink makes none. Any
server with OpenAI's `/v1/images/generations` works, such as stable-diffusion.cpp's.
Its address goes on the Connect screen. The
[Studio README](../../ui/README.md) has the commands.
