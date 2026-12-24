# mini-gpt

**Version 3.0.0** · [Changelog](CHANGELOG.md) · MIT license · Weights: [rasheq/mini-gpt-30m](https://huggingface.co/rasheq/mini-gpt-30m) on Hugging Face · **[Try it in your browser](https://huggingface.co/spaces/rasheq/mini-gpt)**

A 32M-parameter GPT language model built from scratch in plain PyTorch and trained on 2 billion
tokens of English: our own tokenizer, model, data pipeline, training loop and test suite.

No pre-trained weights and no model libraries: every part is written here and trained from
random numbers.

```text
The water cycle is different than the dry cycle. The dry cycle is the first step to decomposition,
and the dry cycle is the second part of this cycle. The dry cycle is the most important part of the
cycle.
```
*Written by v2. The English is fluent; the facts are not reliable.*

## The model (v2)

| | |
|---|---|
| Parameters | 31,991,296 (8 layers, 512 wide, 8 heads, 512-token context) |
| Design | GPT with RoPE, SwiGLU, RMSNorm, QK-norm, attention output gate, weight tying, no biases |
| Tokenizer | our own byte-level BPE, 8,192 tokens |
| Training data | 2.0B tokens: 90% FineWeb-Edu + 10% TinyStories |
| Training | 7,630 steps × 262,144 tokens, AdamW, warm-up + cosine, bf16 mixed precision |

v2 is model 7 plus two attention features from Qwen3.5, trained on the same data with the same
settings. Validation loss went from 3.004 to **2.946** (FineWeb-Edu) and from 1.382 to **1.342**
(TinyStories), and v2 reaches model 7's final loss with about 31% fewer tokens.

- **QK-norm:** each head's query and key are normalized before RoPE, so attention scores stay in a
  steady range.
- **Output gate:** each head's answer is multiplied by `sigmoid(gate(x))` before the heads are
  joined, so a token can turn down what it doesn't need.

The features were picked in [`experiments/`](experiments/): short 200M-token runs that tried each
Qwen3.5 idea against our own baseline, alone and together. Kept: QK-norm and the gate. Dropped:
GQA, partial RoPE, hybrid linear-attention layers (Gated DeltaNet) and multi-token prediction.
They help with long texts, memory or much bigger models, and at a 512-token context they cost
quality or speed. The full results and reasons are in [`experiments/LEARNINGS.md`](experiments/LEARNINGS.md).

## Results

Zero-shot scores from `evaluate.py`, on test data none of the models trained on. GPT-2 124M
(OpenAI, 2019) is scored by the same script, in the same way, as a reference point.

| Test | What it checks | Random | v2 (32M) | Model 7 (30M) | GPT-2 (124M) |
|---|---|---:|---:|---:|---:|
| BLiMP | grammar: pick the correct sentence of a pair | 50% | 76.2% | 76.1% | **82.5%** |
| ARC-Easy | school science questions (acc_norm) | 25% | 40.2% | 39.9% | **40.5%** |
| PIQA | everyday physical common sense (acc_norm) | 50% | 58.5% | 58.2% | **62.5%** |
| HellaSwag | pick the sensible ending of a scene (acc_norm) | 25% | 27.6% | 27.9% | **29.9%** |
| LAMBADA | predict the last word of a passage | 0% | 24.0% | 22.1% | **33.7%** |
| WinoGrande | who a pronoun refers to | 50% | **51.5%** | 50.7% | 50.4% |
| FineWeb-Edu test loss | per character, lower is better | - | 0.775 | 0.790 | **0.719** |
| TinyStories test loss | per character, lower is better | - | **0.385** | 0.397 | 0.622 |

- **v2 vs model 7:** better on both loss tests and on LAMBADA (+1.9 points, more than twice the
  noise). The other changes are smaller than the noise for test sets of these sizes.
- **vs GPT-2:** about 4× smaller and trained on different data (GPT-2: WebText, about 40 GB of web
  pages linked from Reddit). Close on ARC-Easy and HellaSwag, behind on grammar, PIQA and
  long-passage LAMBADA. WinoGrande is at chance for all three.
- **How it's measured:** each answer is scored by log-probability and the highest wins; loss is
  per character so different tokenizers compare fairly. Prompts follow lm-evaluation-harness.
  Other tools can give slightly different numbers for the same model because of prompt formatting.
- Reproduce: `evaluate.py --model v2`, `--model model7`, `--model gpt2`, then `evaluate.py --table`.

## How it grew

This repo started with a character bigram. Each version below is a model that the next one
improved on. Their code is in the [v1.1.0 release](https://github.com/Mohamedrasheq/mini-gpt/tree/v1.1.0).

| # | Model | Data | Parameters | Key result |
|---|---|---|---:|---|
| 1 | Bigram | Tiny Shakespeare (1 MB) | 4,225 | val loss 2.478 per character |
| 2 | 1-head attention | Tiny Shakespeare | 22,721 | val loss 2.330 |
| 3 | GPT small | Tiny Shakespeare | 809,856 | val loss 1.564 |
| 4 | GPT (characters) | Tiny Shakespeare | 10,770,816 | test loss 1.536 per character |
| 5 | GPT (1,024-piece BPE) | Tiny Shakespeare | 11,139,072 | test 1.628 per character: too little data for BPE |
| 6 | GPT stories | TinyStories (246M tokens) | 12,318,720 | clear children's stories, BLiMP 60.4% |
| 7 | GPT FineWeb | FineWeb-Edu + TinyStories (2.0B tokens) | 29,893,120 | val loss 3.004, BLiMP 76.1% |
| **v2** | **+ QK-norm + output gate** | **same as model 7** | **31,991,296** | **val loss 2.946, LAMBADA 24.0%** |

## Files

| File | What it does |
|---|---|
| `tokenizer.py` | Byte-level BPE written from scratch; learns the 8,192-token vocabulary (saved in `data/tokenizer_8k.json`) |
| `prepare_data.py` | Downloads FineWeb-Edu and TinyStories, encodes 1.8B + 0.2B tokens on all CPU cores, holds out val / test |
| `model.py` | The model: RoPE, SwiGLU, RMSNorm, and the v2 switches QK-norm and output gate |
| `train.py` | Training for one GPU (v2 by default; `--qk_norm 0 --attn_gate 0` = model 7): bf16, gradient accumulation, 90/10 data mix, resumable checkpoints, speed test |
| `train_colab.ipynb` | Runs `prepare_data.py` and `train.py` on a Colab GPU |
| `evaluate.py` | The 8 tests for any model, and the comparison table |
| `chat.py` | Type a start, the model continues it |
| `export_onnx.py` | ONNX copy of the released model for the browser demo, with checks |
| `hf_space/` | The browser demo (static Hugging Face Space) |
| `experiments/` | The Qwen3.5 feature tests that chose the v2 design, plus Mixture of Experts tests: code, Colab notebooks, results, learnings |

## Run it

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt

.venv/bin/python prepare_data.py                    # ~7 GB download, ~4 GB of token files
.venv/bin/python train.py --speed_test              # estimates the full run on your GPU first
.venv/bin/python train.py                           # best on a cloud GPU: see train_colab.ipynb
.venv/bin/python evaluate.py --model v2             # the 8 tests (add --quick for a small check)
.venv/bin/python chat.py "The water cycle is"
```

`tokenizer.py` only needs to run if you want to re-learn the tokenizer; the learned one is included.
For the GPT-2 reference, also `pip install transformers`. The code picks the best device it finds:
an NVIDIA GPU (CUDA), an Apple GPU (MPS) or the CPU. Tested with Python 3.14 and PyTorch 2.15.

The trained v2 weights are on Hugging Face: [rasheq/mini-gpt-30m](https://huggingface.co/rasheq/mini-gpt-30m)
(`model.safetensors` + tokenizer + a `generate.py` to try it). Model 7 is in that page's history.

## Next

- Train v2 on more tokens (4-6B), then a slightly larger model.
- Re-test partial RoPE and hybrid layers with a longer context, where they are meant to help.

## Data

- [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), `sample-10BT` (Hugging Face, 2024; ODC-By 1.0).
- [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) V2 (Eldan & Li, 2023; CDLA-Sharing-1.0).
- Tests: [BLiMP](https://github.com/alexwarstadt/blimp) (Warstadt et al., 2020),
  [HellaSwag](https://huggingface.co/datasets/Rowan/hellaswag) (Zellers et al., 2019),
  [LAMBADA](https://huggingface.co/datasets/EleutherAI/lambada_openai) (Paperno et al., 2016),
  [PIQA](https://huggingface.co/datasets/baber/piqa) (Bisk et al., 2020),
  [ARC](https://huggingface.co/datasets/allenai/ai2_arc) (Clark et al., 2018),
  [WinoGrande](https://huggingface.co/datasets/allenai/winogrande) (Sakaguchi et al., 2020).

The scripts download all data. Test sets are used for testing only, never for training or tuning.

## Credits

The design follows GPT-2 (Radford et al., 2019), RoPE (Su et al., 2021), SwiGLU (Shazeer, 2020) and
RMSNorm (Zhang & Sennrich, 2019). v2's QK-norm and attention output gate follow Qwen3.5 (Qwen team,
2026) and gated attention (Qiu et al., 2025); the experiments also tried its Gated DeltaNet layers
(Yang et al., 2024) through flash-linear-attention. The training setup follows Andrej Karpathy's nanoGPT, minbpe,
llama2.c and build-nanogpt work, and the test prompts follow EleutherAI's lm-evaluation-harness.
The code here is written independently.

## License

MIT
