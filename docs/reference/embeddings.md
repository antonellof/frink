# Embeddings and reranking

The guide, with the models to use, is
[Embeddings and reranking](../guide/embeddings.md).

## Embeddings

`POST /v1/embeddings`, as in OpenAI's API.

| Field | What it does | Default |
|---|---|---|
| `input` | A text, or a list of texts | |
| `embedding_type` | How tokens become one vector: `cls`, `mean` or `last` | the model's |
| `encoding_format` | Only `float` | `float` |

```json
{"object": "list", "model": "local",
 "data": [{"object": "embedding", "index": 0, "embedding": [0.012, -0.034, …]}],
 "usage": {…}}
```

Vectors from an embedding model have length 1. Those from a chat model do not, so divide
by the length before you compare them.

## Reranking

`POST /v1/rerank`, also at `/rerank`.

| Field | What it does | Default |
|---|---|---|
| `query` | The question | |
| `documents` | A list of texts | |
| `top_n` | How many to return | all |
| `return_documents` | Includes each text in the answer | `false` |

```json
{"object": "list", "model": "local",
 "results": [{"index": 0, "relevance_score": 8.6}, {"index": 1, "relevance_score": -4.3}],
 "usage": {…}}
```

The best is first. `index` is the place in `documents`. Scores have no fixed range: see
[which head ran](../API.md#which-head-ran-and-why-it-changes-the-scale).

## Scores

`POST /v1/score`, also at `/score`, compares pairs of texts.

| Field | What it does |
|---|---|
| `text_1` | A text, or a list |
| `text_2` | A text, or a list |

One text is compared with every text of the other list. Two lists of the same length are
compared pair by pair. A reranker answers with its own score, and an embedding model with
the similarity of the two vectors; `frink_score_kind` says which.

Every rule and exception: [HTTP API in depth](../API.md#embeddings).
