# Images

A model that reads images comes in two files: the text model and a projector,
usually named `mmproj-….gguf`.

## In the terminal

```bash
frink -m Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf \
  --mmproj mmproj-Qwen2.5-VL-3B-Instruct-f16.gguf \
  --image cat.jpg -p "What is in this picture?" -n 128
```

Repeat `--image` for several. They go before the prompt, or where `<__media__>`
stands in it.

## On the server

```bash
frink serve -m model.gguf --mmproj mmproj.gguf
```

Images are sent as in the OpenAI API, as a `data:` URL:

```python
import base64
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8383/v1", api_key="none")
image = base64.b64encode(open("cat.jpg", "rb").read()).decode()
answer = client.chat.completions.create(
    model="local",
    messages=[{"role": "user", "content": [
        {"type": "text", "text": "What is in this picture?"},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image}"}},
    ]}],
)
print(answer.choices[0].message.content)
```

`/v1/messages` and `/v1/responses` take images in their own forms. The server
does not download pictures from the web. It reads files from one folder when
`--media-path` names it.

## What is supported

- PNG and JPEG, on CPU and Metal builds.
- The projectors of Qwen2-VL, Qwen2.5-VL, Qwen3-VL, Gemma 3, Pixtral, LLaVA,
  SmolVLM, InternVL and MiniCPM-V.
- Audio and video are not supported.

More under [Commands](../reference/run.md#the-prompt) and the
[HTTP API](../API.md#image-input).

## Making images

Frink does not generate images. [Frink Studio](studio.md#images) can use another
server for that.
