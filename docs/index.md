---
layout: home
title: Frink
titleTemplate: A GGUF inference engine in pure Rust
hero:
  name: Frink
  text: Run GGUF models in pure Rust
  tagline: On the CPU, Apple Metal or CUDA, from the command line or behind an OpenAI-compatible server. The commands are llama.cpp's.
  image:
    src: /frink-logo.webp
    alt: Frink
  actions:
    - theme: brand
      text: Quickstart
      link: /guide/quickstart
    - theme: alt
      text: Install
      link: /guide/install
    - theme: alt
      text: GitHub
      link: https://github.com/antonellof/frink
features:
  - title: Checked against llama.cpp
    details: Every architecture that runs is held to llama.cpp's own logits. Any other is refused, with what is missing by name.
    link: /reference/models
    linkText: Models
  - title: The same commands
    details: A llama-cli or llama-server command line works as it is. The differences are listed one by one.
    link: /guide/from-llama-cpp
    linkText: Coming from llama.cpp
  - title: One server, several APIs
    details: OpenAI, Anthropic and Responses requests, tool calls, JSON schemas, images, embeddings and reranking.
    link: /guide/server
    linkText: The server
  - title: Built for several clients
    details: Continuous batching, shared prompts and speculative decoding, each a flag away.
    link: /guide/many-clients
    linkText: Many clients
  - title: Models as they are published
    details: K-quants, IQ types, MXFP4, F16 and BF16, memory-mapped and never unpacked. Also Hugging Face directories.
    link: /guide/choosing-a-model
    linkText: Choosing a model
  - title: A Rust library
    details: Load a model and generate from your own program, with no C or C++ toolchain.
    link: /guide/library
    linkText: Rust library
---
