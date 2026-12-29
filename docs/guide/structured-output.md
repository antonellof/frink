# Structured output

The server can hold an answer to a form. It is enforced on every token, so a
finished answer always has it.

## A JSON schema

```bash
curl http://127.0.0.1:8383/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{
    "messages": [{"role": "user", "content": "Tell me about Rome"}],
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "city",
        "schema": {
          "type": "object",
          "properties": {
            "country": {"type": "string"},
            "population": {"type": "integer"}
          },
          "required": ["country", "population"]
        }
      }
    }
  }'
```

`content` is then a JSON text with both members. A schema that Frink cannot
enforce is a 400 that names the keyword.

An answer cut by `max_tokens` is cut in the middle of the JSON. Check that
`finish_reason` is `stop`.

## Any JSON

`"response_format": {"type": "json_object"}` asks for an object of any shape. Say
in the prompt which members you want.

## A grammar

`grammar` takes llama.cpp's GBNF, for text that is not JSON:

```json
{
  "messages": [{"role": "user", "content": "Is Rome in Italy?"}],
  "grammar": "root ::= \"yes\" | \"no\""
}
```

A request has one of the three. In the terminal, use
[`-j` or `--grammar`](terminal.md#a-fixed-form).

The limits, and how a form works together with thinking, are in the
[HTTP API](../API.md#grammar-constrained-decoding).
