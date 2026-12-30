# Tool calls

A model that was trained to call tools can ask your program to run a function. The
server reads the model's own way of writing a call and returns it in the form of
the API you use.

```python
import json
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8383/v1", api_key="none")
tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "The weather in a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}]
messages = [{"role": "user", "content": "Is it raining in Rome?"}]

reply = client.chat.completions.create(
    model="local", messages=messages, tools=tools,
).choices[0].message
messages.append(reply)

for call in reply.tool_calls or []:
    city = json.loads(call.function.arguments)["city"]
    messages.append({
        "role": "tool",
        "tool_call_id": call.id,
        "content": f"Rain in {city}, 14 degrees",
    })

answer = client.chat.completions.create(
    model="local", messages=messages, tools=tools,
)
print(answer.choices[0].message.content)
```

## Choosing

| `tool_choice` | Effect |
|---|---|
| `"auto"` | The model decides. The default |
| `"none"` | No calls |
| `"required"` | At least one call |
| `{"type": "function", "function": {"name": "get_weather"}}` | That one |

A forced call always has arguments that follow the tool's schema. Under `auto`
this is true for the [formats listed](../API.md#tool-calls-under-auto).

## Which models

The format is recognised from the model's chat template. The
[HTTP API](../API.md#tool-call-formats) lists those that are read. With another
template the call stays in the text of the answer.

## Agents

Coding agents use tools all the time. `frink start claude` opens one on a local model;
see [Agents and editors](../AGENTS_COOKBOOK.md). The server does not run tools or MCP
servers itself.
