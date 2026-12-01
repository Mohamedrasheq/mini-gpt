---
title: mini-gpt
emoji: ✍️
colorFrom: purple
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: A 30M GPT built from scratch, writing in your browser
models:
  - rasheq/mini-gpt-30m
tags:
  - text-generation
  - from-scratch
  - small-language-model
  - onnx
---

# mini-gpt

Type the start of a text and a 30M-parameter GPT, built and trained from scratch, continues it.

- Model: [rasheq/mini-gpt-30m](https://huggingface.co/rasheq/mini-gpt-30m)
- Code: [github.com/Mohamedrasheq/mini-gpt](https://github.com/Mohamedrasheq/mini-gpt)

Runs fully in your browser with [onnxruntime-web](https://onnxruntime.ai/) and the ONNX version of the model (float32, about 137 MB, downloaded once). The tokenizer and the writing loop are JavaScript copies of `tokenizer.py` and `generate.py`.

A base model: it continues text, it doesn't follow instructions, and its facts are not reliable.
