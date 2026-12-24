# Changelog

## 3.1.0 — 2026-12-24

Mixture of Experts tests on top of v2, in `experiments/`. The model is still v2 and unchanged.

### Results

- Four MoE designs, each using the same 1408 feed-forward units per token as dense v2, trained for
  200M tokens: all beat dense by 0.11–0.12 validation loss. Best: 16 experts, pick 4 (3.431 → 3.309).
- About 2.4× slower than dense at this size, so with the same GPU time dense still wins.
  The routing around the experts is the bottleneck, not the expert math.

### Added

- `experiments/model.py`: MoE feed-forward with a top-k router, optional shared expert, aux-loss or
  loss-free bias balancing, and three ways to compute the experts (loop, padded, grouped matmul).
- `experiments/train.py`: MoE flags, automatic batch size from GPU memory, and a retry with a smaller
  batch if memory runs out.
- `experiments/colab_moe.ipynb`, `experiments/colab_moe_speed.ipynb`, and the logs of runs M1–M4.

## 3.0.0 — 2026-12-18

v2 of the model: model 7 plus QK-norm and an attention output gate, both from Qwen3.5, trained on
the same 2B tokens with the same settings. Weights: [rasheq/mini-gpt-30m](https://huggingface.co/rasheq/mini-gpt-30m) (v2; model 7 is in its history).

### Results

- Validation loss 3.004 → 2.946 (FineWeb-Edu) and 1.382 → 1.342 (TinyStories).
- Benchmarks: LAMBADA 22.1% → 24.0%, loss per character lower on both test sets; the other tests
  move by less than the noise.

### Added

- `experiments/`: the tests that chose the v2 design. Each Qwen3.5 feature (QK-norm, output gate,
  GQA, partial RoPE, Gated DeltaNet hybrid layers, multi-token prediction) trained for 200M tokens
  against our own baseline, alone and in combination, with a seed run to measure noise. Includes
  the code, Colab notebooks, every run's log and `LEARNINGS.md`.
- `model.py`: `qk_norm` and `attn_gate` switches (both off = model 7, so old checkpoints still load).
- `train.py`: `--qk_norm` and `--attn_gate` (default on); default output folder `results/v2`.
- `evaluate.py`: `--model v2`, and loading of checkpoints made with `experiments/model.py`.

### Changed

- Browser demo uses v2 and keeps it under a new cache name, so returning visitors get the new model.
- `chat.py` loads `results/v2/best.pt` by default.

## 2.0.0 — 2026-11-21

The repo now holds only model 7, with plain file names. The step-by-step history (models 1-6,
steps 1-10) stays in the [v1.1.0 release](https://github.com/Mohamedrasheq/mini-gpt/tree/v1.1.0).

### Changed

- Files renamed: `tokenizer.py`, `prepare_data.py`, `model.py`, `train.py`, `evaluate.py`,
  `chat.py`, `train_colab.ipynb`. The tokenizer code from steps 7, 8 and 10a is merged into
  `tokenizer.py`; the BLiMP and HellaSwag downloads are part of `evaluate.py`.
- Results live in `results/model7/` and `results/benchmarks/`; the tokenizer in `data/tokenizer_8k.json`.

### Added

- GPT-2 124M as a reference in `evaluate.py` (`--model gpt2`), scored by the same script, and a
  Model 7 vs GPT-2 table in the README.

### Removed

- Steps 1-9 and 10 (check, tokenizer) as separate files, Tiny Shakespeare, the models 1-6 results
  and the HTML report. All of them are in v1.1.0.

## 1.1.0 — 2026-11-21

Model 7: a 30M-parameter GPT trained on 2 billion tokens of English, and a test suite to measure it.

### Models

- **Model 7 (step 10):** 29.9M parameters (8 layers, 512 wide, 512-token context) with RoPE, SwiGLU
  and RMSNorm, an 8,192-token BPE, trained on 1.8B FineWeb-Edu + 0.2B TinyStories tokens.
  BLiMP 76.1%, ARC-Easy 39.9%, PIQA 58.2%, HellaSwag 27.9%, LAMBADA 22.1%;
  FineWeb-Edu test loss 0.790 per character. Better than model 6 on every general-English test.

### Code

- Step 9: BLiMP grammar test, HellaSwag, and one script for 8 tests (TinyStories and FineWeb-Edu
  loss per character, BLiMP, HellaSwag, LAMBADA, PIQA, ARC-Easy, WinoGrande) with a comparison table.
- Step 10: tokenizer fit check, 8K tokenizer, FineWeb-Edu + TinyStories data pipeline (multi-core
  encoding, held-out val/test), model-7 design, single-GPU training (bf16, gradient accumulation,
  resumable checkpoints, speed test), a Colab notebook and a script to try the model.
- Logs no longer include device names or run times.

## 1.0.0 — 2026-11-20

First release: eight steps from a character bigram to a GPT that writes short stories, all written
from scratch in plain PyTorch.

### Models

- **Shakespeare (steps 1-7):** bigram, one attention head, GPT small, GPT full (10.8M parameters,
  test loss 1.536 per character) and the same GPT on a 1,024-piece BPE (test 1.628 per character).
- **TinyStories (step 8):** a 12.3M-parameter GPT with a 4,096-token BPE, trained on 246M tokens.
  Test loss 1.364 per token (perplexity 3.91), val 1.366, no overfitting.

### Code

- Character tokenizer and byte-level BPE tokenizer written from scratch, with an end-of-story token.
- GPT-2 style model: pre-LayerNorm blocks, multi-head causal attention, GELU feed-forward,
  weight tying, AdamW with warm-up and cosine learning rate, best-checkpoint saving, early stopping.
- Deterministic full-pass evaluation on val and test, text generation with temperature and top-k,
  and an HTML report of every model (`results/report.html`).
- Runs on an NVIDIA GPU (CUDA), an Apple GPU (MPS) or the CPU.
