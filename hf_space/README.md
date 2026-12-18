---
title: mini-gpt
emoji: ✍️
colorFrom: purple
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: A 32M GPT built from scratch, writing in your browser
models:
  - rasheq/mini-gpt-30m
tags:
  - text-generation
  - from-scratch
  - onnx
---

# mini-gpt

Type the start of a text and a 32M-parameter GPT (mini-gpt v2), built and trained from scratch, continues it.

- Model: [rasheq/mini-gpt-30m](https://huggingface.co/rasheq/mini-gpt-30m)
- Code: [github.com/Mohamedrasheq/mini-gpt](https://github.com/Mohamedrasheq/mini-gpt)

Runs fully in your browser with [onnxruntime-web](https://onnxruntime.ai/) and the ONNX version of the model (float32, about 145 MB, downloaded once). The tokenizer and the writing loop are JavaScript copies of `tokenizer.py` and `generate.py`.

A base model: it continues text, it doesn't follow instructions, and its facts are not reliable.
