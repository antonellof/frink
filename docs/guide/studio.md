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

Answers show their speed. `+`, a paste or a drop attaches text files, and pictures
when the model reads them. Conversations are kept by the server.

## Models

![The Models screen](../assets/studio-models.webp)

The models in the server's folder: load, unload, download and remove them.

## Activity and Connect

Activity lists the requests this server has answered, from any client. Connect has
the address and ready-made code for the model that is loaded.

![The Activity screen](../assets/studio-activity.webp)

## Images

The **Image** switch asks another server for a picture, since Frink makes none. Any
server with OpenAI's `/v1/images/generations` works, such as stable-diffusion.cpp's.
Its address goes on the Connect screen. The
[Studio README](../../ui/README.md) has the commands.
