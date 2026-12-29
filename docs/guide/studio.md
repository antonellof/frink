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

Answers show their speed, and a long prompt how far it has been read. `+`, a paste or a drop attaches text files, and pictures
when the model reads them. Conversations are kept by the server.

## Models

![The Models screen](../assets/studio-models.webp)

**Your models** are the ones in the server's folder. Load one, or unload it to give
the memory back.

**Explore** searches Hugging Face, or takes a link to a model there. Each model shows
its size, whether it fits in the server's memory, and the best build for it. *Est.
tok/s* appears once a model has answered on this machine: it is judged by that speed
and the size of the file, so it is a rough guide. The search goes from your browser to
Hugging Face, which sees the words and nothing of your chats.

## Activity and Connect

Activity lists the requests this server has answered, from any client. Connect has
the settings for Claude Code, Codex, OpenCode and other tools, and ready-made code,
filled in with this server's address and model.

![The Activity screen](../assets/studio-activity.webp)

## Images

The **Image** switch asks another server for a picture, since Frink makes none. Any
server with OpenAI's `/v1/images/generations` works, such as stable-diffusion.cpp's.
Its address goes on the Connect screen. The
[Studio README](../../ui/README.md) has the commands.
