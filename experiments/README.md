# Experiments: Qwen3.5 ideas on mini-gpt, one change at a time

These runs chose the design of mini-gpt v2: **QK-norm + output gate + full RoPE, all full attention,
no MTP**. At 2B tokens it reached validation loss 2.946 vs model 7's 3.004 (see the end of this page
and `LEARNINGS.md`). The main `model.py` one level up now has the two kept features; this folder keeps
the full experiment code, including the features that were dropped.

| File | What it is |
|---|---|
| `model.py` | model 7 code + one switch per experiment (all off = model 7) |
| `train.py` | model 7 training + the experiment flags |
| `colab.ipynb` | Colab notebook that runs the experiments (Batch 1) |
| `colab_rope_check.ipynb` | one run: QK-norm + gate + full RoPE, to decide full vs partial RoPE |
| `colab_batch2.ipynb` | Batch 2: hybrid layers and MTP (4 runs) |
| `colab_final.ipynb` | final run: QK-norm + gate + full RoPE on the full 2B tokens, compared with model 7 |
| `colab_bench.ipynb` | benchmarks: new design vs model 7 vs GPT-2, same tests and GPU |
| `check_linear.py` | Batch 2 GPU check: fast linear-attention kernel vs the plain version, all designs build |
| `sink.py` | attention sink check: share of attention on the first token |
| `LEARNINGS.md` | what we learned: method, results, reasons, calculations, workflow |
| `results/<run>/` | `history.json` and `train.log` of each run |

Each run = the previous best design + one change. Everything else stays fixed, so any change
in the result comes from that one change.

## Fixed for every run

| Setting | Value |
|---|---|
| Model size | 8 layers × 512 wide × 8 heads, 512-token context (~30M weights) |
| Data | FineWeb-Edu + TinyStories mix (same files as model 7) |
| Training tokens | 200M (763 steps of 262,144 tokens) |
| Learning rate | 1.5e-3 → 1.5e-4, 100 warm-up steps, cosine |
| Seed | 1337 (E0 also runs with seed 1 to measure noise) |
| Measured | val loss (FineWeb-Edu, TinyStories), tokens/s, GPU memory, weights |

## Runs

| Run | Change | Flag | Val FineWeb-Edu | Val TinyStories | Tokens/s | Note |
|---|---|---|---|---|---|---|
| E0 | baseline (model 7 design) | none | 3.5114 | 1.8079 | 132K | L4, 2026-12-17 |
| E0b | baseline, seed 1 | `--seed 1` | 3.5171 | 1.8123 | 132K | luck gap 0.0058 |
| E1 | QK-norm | `--qk_norm 1` | **3.4734** | **1.7850** | 125K | −0.038 vs E0 (6.5× the luck gap): kept |
| E2–E6 | replaced by Batch 1 and Batch 2 below | | | | | |

## Batch 1: QK-norm, output gate, GQA, partial RoPE (one session, 8 runs)

Instead of stacking one feature per session, the four small attention features run together:
each one alone (vs E0), all four together, and all four minus one (is each still needed?).

| Run | QK-norm | Gate | GQA (2 K/V sets) | Partial RoPE (16 of 64) | Flags | Val FineWeb-Edu | Val TinyStories | Tokens/s |
|---|---|---|---|---|---|---|---|---|
| E1 | ✓ | | | | `--qk_norm 1` | 3.4734 | 1.7850 | 125K |
| B1 | | ✓ | | | `--attn_gate 1` | 3.4703 | 1.7790 | 120K |
| B2 | | | ✓ | | `--n_kv_head 2` | 3.5539 | 1.8436 | 137K |
| B3 | | | | ✓ | `--rope_frac 0.25` | 3.5340 | 1.8336 | 128K |
| B4 | ✓ | ✓ | ✓ | ✓ | all four | 3.4605 | 1.7771 | 126K |
| B5 | | ✓ | ✓ | ✓ | all minus QK-norm | 3.5194 | 1.8295 | 128K |
| B6 | ✓ | | ✓ | ✓ | all minus gate | 3.5264 | 1.8163 | 135K |
| B7 | ✓ | ✓ | | ✓ | all minus GQA | **3.4351** | **1.7472** | 117K |
| B8 | ✓ | ✓ | ✓ | | all minus partial RoPE | 3.4794 | 1.7912 | 124K |

Weights: gate +2.1M, GQA −3.1M, QK-norm +1K, partial RoPE 0. Attention sink check: `sink.py`.

Batch 1 results (L4, 2026-12-17/18; luck gap 0.006):

- Alone vs E0: QK-norm −0.038 (better), gate −0.041 (better), GQA +0.043 (worse), partial RoPE +0.023 (worse).
- All four (B4): −0.051. Removing from B4: QK-norm +0.059, gate +0.066, partial RoPE +0.019 (all needed); GQA −0.025 (better without it).
- Best: **B7 = QK-norm + gate + partial RoPE, no GQA: −0.076 vs E0** (13× the luck gap), 11% slower, +2.1M weights.
- Partial RoPE hurts alone but helps with the others: the features interact.
- GQA costs quality here; its gain is K/V memory at long context, which a 512-token model doesn't need.
- Attention sink: under 1% of attention on token 1 in every run (E0 0.6%, gate runs 0.2–0.3%). This model has no real sink at this size and length, so the gate's gain comes from somewhere else.
- RoPE check (B9 = QK-norm + gate + full RoPE, A100, 2026-12-18): **3.4312** / TinyStories 1.7464, vs partial RoPE (B7) 3.4351.
  Difference −0.0039, inside the luck gap, so partial RoPE adds nothing here. **Dropped. Best design: QK-norm + gate + full RoPE.**

## Batch 2: hybrid layers (linear attention) and MTP

Base: QK-norm + output gate + full RoPE, all 8 layers full attention (B9, 3.4312). Everything else as in Batch 1.

| Run | Layers | MTP | Flags (on top of `--qk_norm 1 --attn_gate 1`) | Val FineWeb-Edu | Val TinyStories | Tokens/s |
|---|---|---|---|---|---|---|
| B9 (base) | 8 full | | | 3.4312 | 1.7464 | 533K (A100) |
| C1 | hybrid: 6 linear + 2 full (layers 4, 8) | | `--full_every 4` | 3.4689 | 1.8071 | 328K |
| C2 | 8 linear | | `--full_every 0` | 3.6417 | 1.9144 | 294K |
| C3 | 8 full | ✓ | `--mtp 1` | **3.4228** | **1.7373** | 442K |
| C4 | hybrid | ✓ | `--full_every 4 --mtp 1` | 3.4646 | 1.7966 | 267K |

- Linear layers: Gated DeltaNet, 8 heads × 64, one 64 × 64 sheet per head, short conv over the last 3 tokens, no RoPE,
  output = norm × silu(z). Fast kernel: flash-linear-attention (checked against the plain step-by-step version in `model.py`).
- MTP: one extra full-attention block takes the final notebook + the next token's embedding and predicts the token after next;
  training loss = main + 0.3 × MTP loss. Val loss is the main loss only, so it stays comparable.
- Memory while generating (formula, cell 12): at 32K tokens all full 512 MB, hybrid ~129 MB, all linear ~1 MB.
- Skipped: all linear + MTP (all linear is only a reference point).

Batch 2 results (A100, 2026-12-18; all speeds on A100, so comparable):

- Hybrid vs all full: +0.038 worse (6.5× the luck gap), 38% slower at 512 tokens (328K vs 533K tokens/s).
  Memory saving is real but tiny at our length (2.8 vs 8 MB at 512 tokens; 129 vs 512 MB at 32K).
- All linear vs all full: +0.210 worse. The 2 full layers in the hybrid win back 82% of that gap (0.173 of 0.210).
- MTP on all full: −0.008 (1.4× the luck gap, borderline), 17% slower training (442K), +4M weights (training only).
  MTP on hybrid: −0.004, inside the luck gap.
- Linear attention, like GQA, is a memory feature: at 512-token texts it costs quality and speed and saves little.

Then the final design trains on the full 2B tokens and is compared with model 7.

## Final run (2B tokens, A100, 2026-12-18)

QK-norm + output gate + full RoPE, all full attention, no MTP, trained exactly like model 7:
**val FineWeb-Edu 2.9457 vs model 7 3.0041 (−0.058); TinyStories 1.3415 vs 1.3819 (−0.040).** Details: `LEARNINGS.md` section 11.

## After a Colab session

Download `history.json` and `train.log` from `MyDrive/mini-gpt/exp/<run>/` into `experiments/results/<run>/`.
