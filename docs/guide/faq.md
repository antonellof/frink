# FAQ

## Why was my model refused?

The error says what is missing: usually an architecture, a tensor or a setting in
the file that Frink does not implement. It stops because the alternative is an
answer that looks right and is not. [Models](../reference/models.md) lists what runs, and
[why a model stops](../MODELS.md#why-a-model-stops) explains the messages.

## Why does it say another model is already running?

Two models at once compete for the same cores, and both become slow. Stop the
other one, or pass `--allow-multiple-instances` if you mean it.

## Is it on the GPU?

`frink --list-devices` shows what this build can use, and the lines printed at load
say where the model went. If the GPU is missing, the build may be for the CPU: see
[Install](install.md). Some models keep their attention on the CPU, and the load
says so and why.

## Why did the answer stop early?

In the terminal the default is 128 tokens. Use `-n 1024`, or `-n -1` for no limit.
On the server, look at `finish_reason`: `length` means that `max_tokens` or the
context ended it.

## Why is the text different from llama.cpp's?

Compare at temperature 0 and with `--repeat-penalty 1.0`, which is not Frink's
default on the command line. A seed gives different text in the two programs. If the
text still differs, that is a bug: see
[Checking an answer](from-llama-cpp.md#checking-an-answer).

## Why are the server's answers cut off or repetitive?

Without a temperature in the request or in the model's file, the server uses 0,
which can repeat itself. Send a `temperature`, or start it with `--temp 0.7`.

## The first request says it does not fit

The context is limited by memory. The error has the size that was asked for and the
limit. Lower `max_tokens`, or start with a smaller `-c`, a smaller quantization or
`-ctk q8_0 -ctv q8_0` on the CPU.

## Can it use several GPUs?

No. A model runs on one device.

## Where are the downloads?

`-hf` keeps them in Frink's cache, `~/.cache/frink` unless `FRINK_CACHE` names
another folder. `frink download` puts them where `--local-dir` says.

## Does it send anything anywhere?

It downloads the models you name. Prompts and answers stay on your machine.

## How do I report a bug?

[Open an issue](https://github.com/antonellof/frink/issues) with the command, the
model's address and what was printed. For a security problem, follow
[SECURITY.md](../../SECURITY.md) instead.
