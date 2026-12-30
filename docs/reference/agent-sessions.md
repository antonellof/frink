# Agent sessions

The server can run a coding agent in a project's folder and pass its questions to a web
page, which is **Coding agents** in [Frink Studio](../guide/studio.md#coding-agents). The
agents are Claude Code and pi. To use an agent in a terminal, see [frink start](start.md).

It is off unless you name the folders:

```bash
frink serve -m model.gguf --agent-dir ~/code/my-project
```

`--agent-dir` can be given several times. A session may be in a named folder or in one
below it. The server prints a link with a secret that is new at each start. Whoever has the
link can run programs as you, so give it to nobody.

## What it needs

The server does not start with `--agent-dir` when

- it listens on anything but a loopback address,
- it serves HTTPS,
- its stderr is not a terminal: the link is printed there alone, so that it stays out of
  log files,
- a named folder holds your home folder or the server's own cache,
- another server with `--agent-dir` uses the same cache,
- it runs on something else than macOS or Linux.

## Who may call the routes

Each request needs all of these, or gets a `403` that says which is missing (a `401` for
the key):

| | |
|---|---|
| `Host` | `127.0.0.1`, `localhost` or `[::1]`, with the server's port |
| `Origin` | `http://localhost:5173`, `http://127.0.0.1:5173`, or one on this machine that `--cors-origins` names. A `GET` may leave it out |
| `x-frink-agents` | The secret, which is the part of the link after `#agents=` |
| `FRINK_API_KEY` | When the server has one. It does not stand for the secret |

A Studio on another port, also behind its own proxy, needs `--cors-origins` with its
address. The link then points to the first one named. Only pages on this machine count
(`localhost`, `127.0.0.1` and its like, `[::1]`): another site that `--cors-origins` names
may use the model, but not these routes, and is never in the link.

The link goes to whatever answers on that port. If other people have accounts on this
machine, start Studio before you open the link, and make sure that it is yours: when nothing
listens on the port, another user can, and would get the secret. `localhost` has two
addresses, `127.0.0.1` and `[::1]`, and Vite listens on one of them only, on macOS often on
`[::1]`. Another user can take the other. On such a machine, fix the address on both sides,
and the link names it too:

```bash
npm run dev -- --host 127.0.0.1
frink serve -m model.gguf --agent-dir ~/code/my-project --cors-origins http://127.0.0.1:5173
```

## Questions

An agent reads files inside the session's folder without asking. Everything else waits for
your answer: each command, each change to a file, and a read outside the folder or through
a link that leaves it. There is no "always".

- The question shows all of what will run. A character that is not drawn, a control character
  and a mark that moves the text around it stand as their number: `⟦U+202E⟧`. In commands
  and paths, letters of right-to-left scripts do too, since they change the order in which
  the rest is drawn. In the text of a file they are left as they are; Studio draws them
  from left to right, in the order in which they are stored. Letters that look like others
  are not marked.
- An edit replaces the text that the question shows. If the file does not hold exactly that
  text, the edit is refused without a question and the agent is told to read the file again.
  For a file outside the folder this is checked after your answer. An edit whose old text is
  empty makes a new file.
- With an empty new text Claude Code takes out the line end after the old text too. In a file
  where some lines end in CRLF and some in LF, the lines it edits get LF. The question says
  so. For a file outside the folder it says only that the first may be, since the server
  does not look into such a file before your answer. Claude Code itself does, see
  [below](#claude-code).
- A call that the agent's program finds wrong itself, such as one for a tool it does not
  have, fails without a question. Nothing runs.
- An answer is good once, for one question. If a path leads elsewhere by the time you say
  yes, the call does not run.
- The answer is no after 10 minutes, after 30 seconds without a page on the session, when
  you stop the turn, and when the agent or the server ends. The history says which.
- A question that is too long to be shown whole is answered no.

## What the page does

- It takes the secret out of the address as soon as it runs, and keeps it for that tab
  (`sessionStorage`) until the tab is closed or the server refuses it. It sends it only to
  an API address on this machine, and follows no redirect with it. What answers there may
  pass requests on: Studio's own Vite server drops the secret when its `FRINK_BACKEND` is
  another machine, and any other proxy or tunnel is for you to judge. The browser's own list of visited pages may still have the
  link; the secret in it is worth nothing after the server's next start.
- It keeps nothing else of a session. What you see comes from the server each time.
- It shows no sessions, and does not read the secret, while another page has it in a
  frame. Vite's servers also send `Content-Security-Policy: frame-ancestors 'none'`. **A
  static host has to be told to send that header**: a page cannot say it in its HTML.
- A question is shown as plain text, each character in its own place, spaces included. The
  card shows its notes first. The part that does not fit scrolls, and **Yes** works once its
  end has been in view, which is at once when all of it fits. At another width, or when
  folded lines are opened, that starts again. In a low window all of the card scrolls and
  the buttons stay in sight. Lines of a file that do not
  change, and those past the first 400, are counted and one press away; of the latter it
  says how many are added and removed. They do not have to be opened for a yes.
- A file is called new only when the server says that nothing is at its path.
- What the page does not understand of a question is shown as the server sent it. If there
  is no text to show, there is no yes.
- **No** has the keyboard, unless you are writing. A press counts only once the buttons
  have stood still for half a second before it, so that a card which comes up or moves does
  not take a click meant for something else. That starts again when the window comes to the
  front.
- What the agent says is drawn as in a chat, but no picture is loaded, since its address
  could carry what the agent has read, and code has no Run button. A link whose text is
  another address has its real one beside it. What a tool prints is plain text.
- A tab out of sight goes on following an agent at work, one tab for each session. Leaving
  the page, closing the tab or going to another part of Studio does not stop the agent: its
  questions are then answered no after 30 seconds.

## What this does not protect from

There is no sandbox. A command you allow runs as you, with your files and your network. It
can read what you can read and call the server's other routes. While it runs it can swap a
file for a link just after a later call was checked.

What a command leaves running ends with the session: the server follows the process groups
and sessions that the agent's program and its commands make. A program that was running
before the agent is never ended, also when a command attaches a debugger to it. One that was
started later may be, since the debugger can become its parent. Out of the server's reach are

- a program that makes a session of its own and whose parent ends, both within half a second.
  Most programs that turn themselves into daemons do just that, so they go on,
- one that runs as another user, as with `sudo`,
- one that something else starts for the command, such as `at`, `launchctl`, `systemd-run`
  or Docker,
- what runs in the background when the server itself is killed at once (`SIGKILL`). A command
  in the foreground may go on to its end too. The agent then ends, since nobody answers it.

A project you do not trust can

- tell the model what to do: its `AGENTS.md` is given to it as text, and so is each file it
  reads. It may then ask for something harmful, and your answer decides;
- have its own files read without a question, private ones in the folder included;
- hold scripts that a harmless-looking command runs, such as `make` or `npm test`.

It cannot bring its own extensions, plug-ins, hooks, MCP servers, tools, skills or settings:
they are not loaded.

## What the agent gets

Of the server's environment only `PATH`, `HOME`, `USER`, `LOGNAME`, `SHELL`, `LANG`, `LC_*`,
`TERM` and `TMPDIR`. **Other variables do not reach a session**, tokens and proxies
included. Entries of `PATH` that are not absolute are left out. If the project's commands
need a variable, put it in a file the project reads.

The model is given the first of `AGENTS.override.md`, `AGENTS.md` and `CLAUDE.md` that is in
the session's folder, by the server. It must be a real file there, of text and of at most 64
KiB. A link is not followed, and the history says so. Files in the folders above, and the
one in the agent's own folder in your home, are not used.

The agent's program is the one in the server's `PATH`. What it loads of your own settings
differs, see [Claude Code](#claude-code) and [pi](#pi).

With `FRINK_API_KEY` set, the agent does not get the key. It gets a word of its own that
opens the model's routes (`POST /v1/chat/completions`, `POST /v1/messages`,
`POST /v1/messages/count_tokens`, `GET /v1/models`) and the one on which it asks, until its
program ends. The highest
`priority` it may ask for is the lowest limit in `FRINK_API_KEY_MAX_PRIORITY`, or 0.

### Claude Code

It runs with

```
--bare --print --input-format stream-json --output-format stream-json --verbose
--include-partial-messages --setting-sources= --settings FILE --strict-mcp-config
--mcp-config FILE --permission-prompt-tool mcp__frink__approve --permission-mode manual
--tools Bash,Edit,Read --disable-slash-commands --no-chrome
```

and settings of ours that turn hooks off and have it ask before every tool, reads included.
It asks this server, by calling a tool of the MCP server at
`POST /admin/agents/sessions/{session_id}/ask`, and the rules above decide. That route takes
no answers. It is open to a request with the word that this run of the program has in a
file, and closed to every web page.

- **Your own Claude Code settings do not apply**, and neither do the project's: settings
  files, permission rules, hooks, MCP servers, plug-ins, skills, commands, subagents and
  memory. It uses no login of yours and keeps its conversations in the session's folder, not
  in `~/.claude`. The settings that an administrator has put on the machine still apply, and
  nothing here turns them off.
- It is told to send no telemetry, error reports or feedback and to look for no updates, and
  it has no tool for the web. The model it uses is this server's.
- A command runs in `bash` with the variables listed above and `GIT_EDITOR=true`, without
  your aliases and shell functions, and always starts in the session's folder. Claude Code
  does run your shell's own startup files (`~/.zshenv`, `~/.zshrc` or `~/.bashrc`) around a
  command that you allowed. What they set does not reach the command.
- An `@name` in a message is not replaced by the file, and a message that starts with `/` is
  for the model like any other.
- It checks an edit itself before it asks, also one of a file outside the folder, and what
  fails there comes back to the model without a question. Nothing is changed, but the model
  learns whether the file is there, whether it is a folder or a notebook, whether you may
  read it, and whether it changed since it was read. It learns nothing of a file's text,
  unless you have allowed a read of that file: then also whether a text it guesses is in the
  file, the part that it was not shown included. A read of a file outside always asks first,
  but for a path that leads nowhere certain, such as a link to nothing, which is refused.
  Hooks do not run in this mode, and no setting was found that puts the question first.
- A stop ends the program as well. The next message starts it again, in the same
  conversation.
- It writes a log of its connection to the server in its usual cache folder in your home
  (`~/Library/Caches/claude-cli-nodejs` on macOS). No message or command is in it. It keeps
  lock files in `~/.local/state/claude/locks`.
- On macOS it runs `security find-generic-password` once, to look in your keychain for a
  login of this session's own folder. There is none, since nobody logs in there, and your own
  login has another name. No documented setting leaves the look-up out. It uses no login in
  this mode, by its documentation and as tried: a made-up one that it was given there was not sent.
  `CLAUDE_CODE_CERT_STORE=bundled` keeps it from loading the system's certificates.

The path of the server's cache (`FRINK_CACHE`) must not have a space followed by a hyphen:
Claude Code would cut the path of the script that runs its commands there. Such a session is
refused.

The model needs a context of more than 24,000 tokens (`-c 32768`, say). With less, Claude
Code makes a summary of the conversation before every answer, so the session is refused.

It connects before the first message is sent, and says its version then. Only 2.1.358 is
accepted, the version this was tried with. Another one is refused by name. At the start of
each turn it reports its folder, tools, MCP servers, plug-ins and permission mode, and the
session ends if one of them is not as above. It also ends when Claude Code reports that a
tool ran which had no yes, which is a check after the fact.

### pi

Your settings of pi in your home folder still apply. Its `APPEND_SYSTEM.md` does only when
the project has no file of the above. It runs with

```
--mode rpc --no-approve --no-extensions --no-mcp --no-skills --no-prompt-templates
--no-themes --no-context-files --offline --tools read,bash,edit,write
```

and one extension of ours, which holds each tool call back until it is answered. The
session ends if that extension has not reported in, with these four tools and no other,
before the first message.

It also ends when pi reports that a tool ran which had no yes. That is a check after the
fact, for a pi that no longer waits for the extension: pi runs the calls of one answer side
by side, so all of them may have run by then. A call that failed without any output is not
noticed.

Only pi 1.10.0 is accepted, the version this was tried with. Another one is refused by name.

### Codex

Codex does not run in a session, and asking for `codex` is refused with the reason. It was
tried as 0.167.2, by its app-server protocol, with a home folder of the session's own and
the project marked as `untrusted`. It asks before each command and each change to a file
then. It does not ask before it types into a terminal that an allowed command left open, so
in an open shell further commands run without a question, reads outside the folder included.

The tool that does this is `write_stdin`. By Codex's documentation only an administrator's
`requirements.toml` turns it off, and a hook does not see it. `frink start codex` runs Codex
in your terminal, with its own rules.

## Routes

| Route | What it does |
|---|---|
| `GET /admin/agents/sessions` | The named folders, the agents, the sessions, newest first, and how long a question waits: `answer_within_ms`, and `page_within_ms` without a page |
| `POST /admin/agents/sessions` `{"agent":"claude","folder":"/…","text":"…"}` | Starts a session with a first message |
| `GET /admin/agents/sessions/{session_id}/events` | Its history, then what is added, as server-sent events. `?after=N` or `Last-Event-ID` continues after event N |
| `POST /admin/agents/sessions/{session_id}/message` `{"text":"…"}` | The next message. It starts the program again if it has ended, in the same conversation |
| `POST /admin/agents/sessions/{session_id}/answer` `{"ask":"…","yes":true}` | Answers the question with that `id` |
| `POST /admin/agents/sessions/{session_id}/stop` | Ends the turn, with open questions answered no. A second stop, or one between turns, ends the program |
| `POST /admin/agents/sessions/{session_id}/delete` | Deletes a session whose program has ended |
| `POST /admin/agents/sessions/{session_id}/ask` | For the agent's program, not for a page: where [Claude Code](#claude-code) asks before a tool runs |

The `agent` is `claude` or `pi`. `codex` is [refused](#codex).

An event has a number `n`, a time `at` in milliseconds, and a `type`:

| `type` | Fields |
|---|---|
| `started` | `continued` |
| `user`, `text`, `thought`, `notice` | `text`. Successive `text` events are pieces of one answer |
| `tool_started` | `call`, `tool`, `input` as JSON text |
| `tool_ended` | `call`, `output`, `failed`. The output comes once, at the end |
| `asked` | `ask`: `id`, `call`, `tool`, `kind` (`command`, `read`, `write`, `edit`, `other`) with its fields, `input`, `notes`. Of a `write`, `before` is what the file holds now, `null` when there is none or a note says why it is not shown, and `new_file` is true only when nothing is at the path |
| `answered` | `ask`, `yes`, `by`: `user`, `timeout`, `no_page`, `stopped` or `ended` |
| `turn_ended` | `stopped` |
| `ended` | `reason`, `code`, `stderr` |

`tool` is `bash`, `read`, `edit` or `write` for every agent, with the same `input`. Another
name is one that the agent's program does not have.

What an agent says is not checked by anyone. A page must show it as text, never as HTML.

## Limits

| | |
|---|---|
| Programs at once | 4 |
| Sessions kept | 200 |
| Pages that follow one session | 16 |
| A message, as JSON | 256 KiB |
| One line from the agent | 32 MiB |
| One event | 1 MiB |
| A session's history | 64 MiB |
| From the start to the agent's report | 60 s |
| From a stop to the end of the turn | 10 s |
| From the request to end to the end by force | 5 s |

Past one of them you are told, by an error or in the history. A tool's input or output that
is too long for one event is replaced by its size.

## On disk

A session is a folder, `agents/<id>/` in the cache (`FRINK_CACHE`, `~/.cache/frink`), that
only you can open. It has `session.json`, `events.jsonl` and the agent's own files. It stays
until you delete the session.

When the server stops, by Ctrl-C too, it ends the agents' programs and
[what they started](#what-this-does-not-protect-from).
