# Containers and security

## Docker

Each release has Linux x86-64 images: `vX.Y.Z` for the CPU and `vX.Y.Z-cuda`
for NVIDIA GPUs. Put the [latest release](https://github.com/antonellof/frink/releases/latest)
in `TAG`.

::: code-group

```bash [CPU]
export TAG=vX.Y.Z FRINK_API_KEY=change-me
docker run --rm -p 127.0.0.1:8383:8383 \
  --mount "type=bind,src=$PWD/models,dst=/models,readonly" \
  -e FRINK_MODEL_PATH=/models/model.gguf -e FRINK_API_KEY \
  "ghcr.io/antonellof/frink:$TAG"
```

```bash [CUDA]
export TAG=vX.Y.Z FRINK_API_KEY=change-me
docker run --rm --gpus all -p 127.0.0.1:8383:8383 \
  --mount "type=bind,src=$PWD/models,dst=/models,readonly" \
  -e FRINK_MODEL_PATH=/models/model.gguf -e FRINK_API_KEY \
  "ghcr.io/antonellof/frink:$TAG-cuda"
```

:::

The model must be readable by user 10001. For CUDA the host needs the NVIDIA
Container Toolkit. [Containers](../CONFIG.md#containers) has the details.

## A key

```bash
frink serve -m model.gguf --host 0.0.0.0 --api-key-file keys.txt
```

Clients send it as `Authorization: Bearer …` or `x-api-key: …`. It protects every
route but `/health`, the admin routes included. Without a key the server refuses
to listen on an address that others can reach.

## TLS and browsers

`--ssl-cert-file` and `--ssl-key-file` turn on HTTPS. A web page from another
address needs `--cors-origins` with that exact address.

## Limits

| Setting | Effect |
|---|---|
| `-c` | The longest prompt and answer together |
| `-np` | Answers at a time |
| `FRINK_CB_MAX_QUEUE` | Requests that may wait |
| `FRINK_RATE_LIMIT_PER_MINUTE` | Requests in a minute, for the whole server |

## Under a supervisor

`--port 0` takes a free port, and the server prints one line of JSON to standard
output when it is ready, with the address.
[Commands](../CLI.md#running-under-a-supervisor) shows it. To stop without cutting
answers off, see [a clean stop](../reference/managing.md#before-stopping).

## Reporting a problem

Report a vulnerability in private, as [SECURITY.md](../../SECURITY.md) describes.
