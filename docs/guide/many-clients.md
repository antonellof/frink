# Many clients

By default the server answers one request at a time and the others wait. That is
the fastest for one person or one agent. For more, choose what your clients have
in common.

## Several requests at a time

```bash
frink serve -m model.gguf -np 4
```

Continuous batching: up to four answers are written together, and a new request
joins while others are running. `-cb` does the same without a limit. Each answer
is a little slower and all of them together are faster.

## One client, long conversations

An agent sends the whole conversation at every step. Keep it, and only the new
part is read:

```bash
FRINK_PREFIX_CACHE_ENTRIES=2 frink serve -m model.gguf
```

Each entry is a full copy of a conversation, so one or two are enough. It works on
the one-at-a-time path, not with `-np`.

## Many clients, one system prompt

Paged memory stores the common beginning of the prompts once, and works with
batching:

```bash
FRINK_PAGED_KV_BLOCKS=4096 FRINK_PAGED_KV_BLOCK_SIZE=16 \
  frink serve -m model.gguf -np 8
```

`usage.cached_tokens` in an answer says how much of its prompt was already there.
Clients that must not learn about each other's prompts send a different
`cache_salt`.

## Which one

| Clients | Setting |
|---|---|
| One agent or person | `FRINK_PREFIX_CACHE_ENTRIES=2`, which [`frink start`](../reference/start.md) sets |
| Several, with different prompts | `-np N` |
| Several, with the same system prompt | `FRINK_PAGED_KV_BLOCKS` and `-np N` |

## When it is full

Requests wait in a queue. When the queue is full the answer is `503` with a
`Retry-After`; a request that could never fit is a `400`.
[Errors](../reference/errors.md) tells them apart.

Some models have an engine of their own and are always served one at a time:
Gemma 4, GLM-5.2, DeepSeek-V4, Mistral 5 and
[a few others](../AGENTS_COOKBOOK.md#several-agents).
