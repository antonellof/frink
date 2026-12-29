# Speculative decoding

A cheap guess of the next few tokens is checked by the model in one step. The
guesses that agree with the model are kept, so an answer may take fewer steps. A
wrong guess costs time and never changes which token is chosen.

## On the server, without a second model

It is already on. The server looks for the latest words earlier in the
conversation and proposes what followed them. This helps when an answer repeats its
prompt: editing code, summaries, extracting data.

`--spec-type` picks another way to guess from earlier text, on the server and on
the command line. The names are llama.cpp's: `ngram-simple`, `ngram-map-k`,
`ngram-map-k4v`, `ngram-mod` and `ngram-cache`.

```bash
frink serve -m model.gguf --spec-type ngram-mod
frink -m model.gguf --spec-type ngram-simple -p "Write a haiku" -n 64
```

`--spec-type none` turns drafting off. Each type and its sizes are in the
[command line reference](../reference/run.md#speculative-decoding).

## With a draft model

A small model of the same family proposes the tokens:

```bash
frink serve -m big.gguf -md small.gguf
frink -m big.gguf -md small.gguf -p "Write a haiku" -n 64
```

Both must have the same vocabulary. `--draft-max` is how many tokens are proposed
in one step, 3 by default.

A DFlash draft is a model made to draft for one other model. It is used the same
way, and recognised from its file.

## Is it helping?

`usage` in an answer counts the tokens that were proposed and those that were kept.
When few are kept, drafting is not worth it for that kind of text.

Where drafting is refused, and what decides an answer that is nearly a tie, is in
the [HTTP API](../API.md#speculative-decoding).
