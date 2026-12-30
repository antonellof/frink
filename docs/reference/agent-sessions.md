# Agent sessions

The server can run a coding agent in a project's folder and pass its questions to a web
page. This is what a page of Frink Studio will use; the page itself is not there yet, and
the first agent is pi. To use an agent in a terminal, see [frink start](start.md).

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
| `Origin` | `http://localhost:5173`, `http://127.0.0.1:5173`, or one that `--cors-origins` names. A `GET` may leave it out |
| `x-frink-agents` | The secret, which is the part of the link after `#agents=` |
| `FRINK_API_KEY` | When the server has one. It does not stand for the secret |

A Studio on another port, also behind its own proxy, needs `--cors-origins` with its
address. The link then points to it.

## Questions

An agent reads files inside the session's folder without asking. Everything else waits for
your answer: each command, each change to a file, and a read outside the folder or through
a link that leaves it. There is no "always".

- The question shows all of what will run. A character that is invisible or that moves the
  text around it stands as its number: `⟦U+202E⟧`.
- An answer is good once, for one question. If a path leads elsewhere by the time you say
  yes, the call does not run.
- The answer is no after 10 minutes, after 30 seconds without a page on the session, when
  you stop the turn, and when the agent or the server ends. The history says which.
- A question that is too long to be shown whole is answered no.

## What this does not protect from

There is no sandbox. A command you allow runs as you, with your files and your network. It
can read what you can read and call the server's other routes. While it runs it can swap a
file for a link just after a later call was checked. A program it detaches from the session
ends neither with the session nor with the server.

A project you do not trust can

- tell the model what to do: `AGENTS.md` and `CLAUDE.md` are given to it as text, and so is
  each file it reads. It may then ask for something harmful, and your answer decides;
- have its own files read without a question, private ones in the folder included;
- hold scripts that a harmless-looking command runs, such as `make` or `npm test`.

It cannot bring its own extensions, tools, skills or settings: they are not loaded.

## What the agent gets

Of the server's environment only `PATH`, `HOME`, `USER`, `LOGNAME`, `SHELL`, `LANG`, `LC_*`,
`TERM` and `TMPDIR`. **Other variables do not reach a session**, tokens and proxies
included. Entries of `PATH` that are not absolute are left out. If the project's commands
need a variable, put it in a file the project reads.

The agent's program is the one in the server's `PATH`. Your own settings of the agent, in
your home folder, still apply.

With `FRINK_API_KEY` set, the agent does not get the key. It gets a word of its own that
opens `POST /v1/chat/completions` and `GET /v1/models`, until its program ends.

pi runs with

```
--mode rpc --no-approve --no-extensions --no-mcp --no-skills --no-prompt-templates
--no-themes --offline --tools read,bash,edit,write
```

and one extension of ours, which holds each tool call back until it is answered. The
session ends if that extension has not reported in, with these four tools and no other,
before the first message.

## Routes

| Route | What it does |
|---|---|
| `GET /admin/agents/sessions` | The named folders, the agents, and the sessions, newest first |
| `POST /admin/agents/sessions` `{"agent":"pi","folder":"/…","text":"…"}` | Starts a session with a first message |
| `GET /admin/agents/sessions/{session_id}/events` | Its history, then what is added, as server-sent events. `?after=N` or `Last-Event-ID` continues after event N |
| `POST /admin/agents/sessions/{session_id}/message` `{"text":"…"}` | The next message. It starts the program again if it has ended, in the same conversation |
| `POST /admin/agents/sessions/{session_id}/answer` `{"ask":"…","yes":true}` | Answers the question with that `id` |
| `POST /admin/agents/sessions/{session_id}/stop` | Ends the turn, with open questions answered no. A second stop, or one between turns, ends the program |
| `POST /admin/agents/sessions/{session_id}/delete` | Deletes a session whose program has ended |

An event has a number `n`, a time `at` in milliseconds, and a `type`:

| `type` | Fields |
|---|---|
| `started` | `continued` |
| `user`, `text`, `thought`, `notice` | `text`. Successive `text` events are pieces of one answer |
| `tool_started` | `call`, `tool`, `input` as JSON text |
| `tool_ended` | `call`, `output`, `failed`. The output comes once, at the end |
| `asked` | `ask`: `id`, `call`, `tool`, `kind` (`command`, `read`, `write`, `edit`, `other`) with its fields, `input`, `notes` |
| `answered` | `ask`, `yes`, `by`: `user`, `timeout`, `no_page`, `stopped` or `ended` |
| `turn_ended` | `stopped` |
| `ended` | `reason`, `code`, `stderr` |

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

When the server stops, by Ctrl-C too, it ends the agents' programs and what they started.
