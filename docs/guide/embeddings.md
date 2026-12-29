# Embeddings and reranking

## Embeddings

Serve a model made for it, such as BGE:

```bash
frink serve -m bge-small-en-v1.5-q8_0.gguf
```

```bash
curl http://127.0.0.1:8383/v1/embeddings \
  -H 'content-type: application/json' \
  -d '{"input": ["a cat", "a kitten", "a train"]}'
```

Each vector has length 1, so the dot product of two is their similarity.

To have embeddings beside a chat model, name the second file in a variable:

```bash
FRINK_EMBEDDING_MODEL_PATH=bge-small-en-v1.5-q8_0.gguf frink serve -m model.gguf
```

Without an embedding model, the route pools the chat model's own states. It works,
but that model was not trained for it.

## Reranking

A reranker reads a question together with each document and scores the pair. It is
slower than comparing embeddings and more exact, so it is often used on the best
results of a first search.

```bash
frink serve -m reranker.gguf

curl http://127.0.0.1:8383/v1/rerank \
  -H 'content-type: application/json' \
  -d '{
    "query": "How many people live in Berlin?",
    "documents": ["Berlin has 3.7 million inhabitants.", "Berlin is a city of museums."],
    "top_n": 1
  }'
```

`results` has the best first, and `index` is the document's place in your list. Use
the scores to order documents, and read
[which head ran](../API.md#which-head-ran-and-why-it-changes-the-scale) before you
compare one to a fixed number.

## Which models

Encoders of the BERT family with a WordPiece tokenizer:
[the list](../API.md#an-encoder-as-the-served-model).
