# Quickstart

From nothing to a model that answers over HTTP. You need
[Frink installed](install.md) and about 2 GB of disk.

## 1. Run a prompt

```bash
frink -hf Qwen/Qwen3-1.7B-GGUF:Q8_0 -p "Explain quantization in two sentences" -n 256
```

`-hf` names a Hugging Face repository and, after the colon, one of its
quantizations. The model is downloaded once and kept in Frink's cache. For a
file you already have, use `-m model.gguf`.

`-n` is the most tokens to generate.

## 2. Choose where it runs

```bash
frink -m model.gguf -p "Hello" -ngl all   # on the GPU
frink -m model.gguf -p "Hello" -ngl 0     # on the CPU
```

A model runs whole on one backend: `-ngl` takes `all` or `0`, and a count
below the number of layers is refused.

## 3. Start the server

```bash
frink serve -hf Qwen/Qwen3-1.7B-GGUF:Q8_0 --alias local
```

It listens on `127.0.0.1:8383`. `--alias` is the name that clients see.

## 4. Send a request

::: code-group

```bash [curl]
curl http://127.0.0.1:8383/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model": "local", "messages": [{"role": "user", "content": "Hi"}]}'
```

```python [Python]
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8383/v1", api_key="none")
answer = client.chat.completions.create(
    model="local",
    messages=[{"role": "user", "content": "Hi"}],
)
print(answer.choices[0].message.content)
```

```js [JavaScript]
import OpenAI from "openai";

const client = new OpenAI({
  baseURL: "http://127.0.0.1:8383/v1",
  apiKey: "none",
});
const answer = await client.chat.completions.create({
  model: "local",
  messages: [{ role: "user", content: "Hi" }],
});
console.log(answer.choices[0].message.content);
```

:::

Qwen3 thinks before it answers. The thought is in `reasoning_content`, apart
from the answer in `content`.

## 5. Chat in the terminal

With the server running, in another terminal:

```bash
frink chat --system "Be brief."
```

`/clear` starts again and `/quit` leaves.

## Next

- [Choosing a model](choosing-a-model.md)
- [Agents and editors](../AGENTS_COOKBOOK.md)
- [Frink Studio](studio.md), a web page for the same server
