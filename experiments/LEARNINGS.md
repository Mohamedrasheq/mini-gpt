# What we learned: E0–E1 and Batch 1

Notes to reuse when planning the next experiments. Results tables per run are in `README.md`.
Dates: 2026-12-16 to 2026-12-18. GPU: Colab L4.

## 1. How the experiments are set up

| Setting | Value | Why |
|---|---|---|
| Base model | mini-gpt model 7 design: 8 layers × 512 wide × 8 heads (head size 64), 512-token context, 8,192 vocab, ~29.9M weights | we know every part of it, so any change is ours |
| Data | FineWeb-Edu 90% + TinyStories 10% (same files as model 7) | same data for every run |
| Training length | 200M tokens per run (not model 7's 2B) | ~10× cheaper; differences between designs show up early |
| Steps | 200M ÷ 262,144 tokens per step = **763 steps** | |
| Learning rate | 1.5e-3 → 1.5e-4, 100 warm-up steps, cosine | same for every run |
| Seed | 1337 (E0b uses seed 1) | |
| Checks | val loss every 50 steps, checkpoint every 100 steps | |
| Each run | trains from scratch | a new design does not fit old weights |

**Why model 7 itself can't be the baseline:** it trained 10× longer (2B tokens, 7,630 steps, 300 warm-up).
More training means lower loss, so the comparison would measure training length, not design.
Its step-763 numbers don't work either: its learning rate was set for 7,630 steps and was still high there.

## 2. How to read the numbers

- **Loss** = how wrong the next-token guesses are. Lower is better.
  e^loss ≈ how many tokens the model is "choosing between": start 9.1 ≈ a random guess over all 8,192 tokens (ln 8,192 = 9.01);
  E1 end 3.47 → e^3.47 ≈ 32.
- **Val** = text never used for training, the same fixed windows every check. Two sets: FineWeb-Edu (main) and TinyStories.
- **Luck gap** = E0 vs E0b: same design, different seed. **0.0058.** A change only counts if it moves the loss by more than this.
- **Early steps are noisy:** at step 100, E0 and E0b differed by 0.08. Judge from the end, and check the curve stays ahead.
- **Seed** = sets the random starting weights and the batch order. It moves the result both ways (±), it does not make it worse.

## 3. Method lessons

- **Stacking one feature per session is slow.** Trying every on/off mix is expensive (4 features = 16 runs; 6 features = 64 runs ≈ 27 h).
- **Batch method used in Batch 1** (4 features, 8 new runs in one session):
  - each feature **alone** vs baseline: does it help by itself?
  - **all together**: the total gain
  - **all minus one**: is each one still needed when the others are on? (removing it hurts = needed)
  - pairs skipped: they don't decide the final design; run a single pair later only if a result is surprising.
- **Features interact.** Partial RoPE hurt alone but was needed with the others. Testing only one at a time would have dropped it by mistake.
- **Judge each feature on its own job.** Quality features → loss. Memory features (GQA, hybrid layers) → memory and speed too.
- **Check the reason, not just the score.** The gate helped, but not through the attention sink (there was none).

## 4. Results

Val FineWeb-Edu loss after 200M tokens. Negative "vs E0" = better.

| Run | QK-norm | Gate | GQA | Partial RoPE | Loss | vs E0 | Tokens/s | Weights |
|---|---|---|---|---|---|---|---|---|
| E0 | | | | | 3.5114 | — | 132K | 29,893,120 |
| E0b (seed 1) | | | | | 3.5171 | +0.0058 | 132K | 29,893,120 |
| E1 | ✓ | | | | 3.4734 | −0.0380 | 125K | 29,894,144 |
| B1 | | ✓ | | | 3.4703 | −0.0411 | 120K | 31,990,272 |
| B2 | | | ✓ | | 3.5539 | +0.0425 | 137K | 26,747,392 |
| B3 | | | | ✓ | 3.5340 | +0.0226 | 128K | 29,893,120 |
| B4 | ✓ | ✓ | ✓ | ✓ | 3.4605 | −0.0509 | 126K | 28,845,568 |
| B5 | | ✓ | ✓ | ✓ | 3.5194 | +0.0080 | 128K | 28,844,544 |
| B6 | ✓ | | ✓ | ✓ | 3.5264 | +0.0151 | 135K | 26,748,416 |
| **B7** | ✓ | ✓ | | ✓ | **3.4351** | **−0.0763** | 117K | 31,991,296 |
| B8 | ✓ | ✓ | ✓ | | 3.4794 | −0.0320 | 124K | 28,845,568 |

**Removing one feature from B4** (B5–B8 minus B4; positive = removing it hurts = needed):

| Removed | Change | Verdict |
|---|---|---|
| QK-norm (B5) | +0.0589 | needed |
| Gate (B6) | +0.0659 | needed (most) |
| GQA (B7) | −0.0254 | better without it |
| Partial RoPE (B8) | +0.0189 | needed (weakest margin) |

**Best design: B7 = QK-norm + gate + partial RoPE, no GQA.** −0.0763 vs E0 (13× the luck gap), TinyStories 1.7472 vs 1.8079.
Cost: 11% slower (117K vs 132K tokens/s), 7% more weights (+2.1M).

**E1 loss curve vs E0** (val FineWeb-Edu): ahead at every check from step 250; gap 0.053 at step 300, 0.044 at 500, 0.038 at 763 (slowly shrinking).
No loss spikes in E0, E0b or E1; gradient size almost the same (median ~0.27). The baseline was already stable at this size.

**Batch 1 loss curves** (val FineWeb-Edu, from `results/<run>/history.json`):

| Step | E0 | E1 | B1 | B2 | B3 | B4 | B7 | B8 |
|---|---|---|---|---|---|---|---|---|
| 100 | 5.520 | 5.602 | 5.099 | 5.526 | 5.614 | 5.147 | 5.133 | 5.142 |
| 300 | 4.075 | 4.022 | 3.965 | 4.155 | 4.142 | 3.910 | 3.926 | 3.997 |
| 500 | 3.673 | 3.629 | 3.624 | 3.741 | 3.704 | 3.603 | 3.583 | 3.634 |
| 763 | 3.511 | 3.473 | 3.470 | 3.554 | 3.534 | 3.461 | 3.435 | 3.479 |

- **The gate mostly makes the model learn faster early.** At step 100 every gate run is at 5.10–5.25, every run without it at 5.50–5.61.
  B7's lead over E0 shrinks over training: −0.387 (step 100) → −0.090 (500) → −0.076 (763), levelling off near the end.
  So part of the gain is speed of learning, and it may shrink more with 2B tokens.
- **Partial RoPE's effects fade with training, both ways.** Alone (B3 − E0): +0.115 at step 200 → +0.023 at 763.
  Needed in the full set (B8 − B4): +0.087 at step 300 → +0.019 at 763. With longer training it may matter little either way.
- **All 11 runs were stable:** no loss spikes; median gradient size 0.24–0.32. Gate runs have slightly smaller gradients (0.24–0.25).

**Attention sink check** (share of attention on token 1, query positions 16+, `sink.py`):

| Run | Gate | On token 1 |
|---|---|---|
| E0 | off | 0.6% |
| E1 | off | 0.4% |
| B6 | off | 0.5% |
| B1 | on | 0.2% |
| B4 | on | 0.3% |

No run has a real sink (all under 1%), so the gate's gain does not come from removing one.

## 5. Why each feature helped or hurt (our best explanation, not proven)

| Feature | Result | Most likely reason |
|---|---|---|
| QK-norm (a3) | keep | keeps Q·K scores in a steady range, so softmax doesn't get too sharp and every head keeps learning; more learning from the same tokens. Its anti-crash benefit matters more at large scale. |
| Output gate (a10) | keep | adds a real switch between "mix V" and the O table (two tables in a row act like one); each token keeps or drops parts of each head's answer. Part of the gain may come from its +2.1M weights. Not from the sink. |
| GQA (a2) | drop | heads share K/V = less detail and 10% fewer weights. Its job is a smaller KV cache at long context; a 512-token model doesn't need that. |
| Partial RoPE (a4) | keep | alone: only 16 of 64 numbers carry position, so word order gets weaker, and the long-distance benefit barely exists in 512-token texts. With QK-norm + gate it helps; our guess is QK-norm keeps the unturned "meaning" part well behaved and the gate lets heads use it selectively. Unconfirmed. |

## 6. What may change at a bigger size or longer training

These results hold for 30M weights, 200M tokens, 512-token context.

| Feature | At a bigger size / longer training / longer context |
|---|---|
| Gate | sinks appear, so it may help more |
| QK-norm | prevents crashes at large scale, so it may matter more |
| GQA | costs less quality with many heads; memory saving matters at long context. Could come back. |
| Partial RoPE | may help more at long context; also the most likely to flip at 2B (weakest margin) |

## 7. Calculations to reuse

| What | Formula | Example |
|---|---|---|
| Steps | tokens ÷ 262,144 | 200M → 763 |
| Run time | tokens ÷ tokens per second | 200M ÷ 125K/s ≈ 27 min (+ checks) on L4 |
| Credits | rate × hours | L4 2.73/h × 4 h ≈ 11 |
| QK-norm weights | 2 norms × head size × layers | 2 × 64 × 8 = 1,024 |
| Gate weights | width × width × layers | 512 × 512 × 8 = 2,097,152 |
| GQA saving | 2 (K and V) × width × (width − kv sets × head size) × layers | 2 × 512 × (512 − 128) × 8 = 3,145,728 |
| Partial RoPE weights | none (only which numbers are turned) | 16 of 64 turned (rope_frac 0.25) |
| Luck rule | a change counts if \|Δ loss\| > luck gap | 0.0058 |
| A 2B-token run | 2B ÷ 125K/s ≈ 4.4 h on L4 | ≈ 12 credits |

**Measured speed on A100:** 533K tokens/s for QK-norm + gate (≈4.3× the L4); one 200M-token run ≈ 7 min of training.

**Measured speed and cost (L4):** ~125–137K tokens/s depending on the design; one 200M run ≈ 28 min ≈ 1.3 credits;
Batch 1 (8 runs + checks) ≈ 4 h ≈ 11 credits. Rate seen in Colab: 2.73 credits/hour.
(Earlier guesses of ~175K tokens/s and ~5 credits/hour were too high; use the measured numbers.)

## 8. Colab workflow lessons

- Keep the laptop **open and plugged in**; closing it stopped the session once (E1 had already finished; it showed `Resumed from step 763`).
- Checkpoint every **100** steps (was 500: with 763 steps, a stop before 500 meant starting over).
- Token files are saved once to `MyDrive/mini-gpt/data` and copied back each session (minutes instead of 30–60 min).
- A finished run re-run just prints its final result in seconds; an unfinished one continues from its last checkpoint.
- If a cell fails, "Run all" stops and the runtime keeps billing: check in once in a while; run the shutdown cell at the end.
- Upload only `mini-gpt-exp.zip` to Drive; download only `history.json` + `train.log` per run (the `.pt` files are ~480 MB per run).
- Everything stays local; GitHub push only after all experiments are done.

## 9. Open questions and next steps

- **Done: RoPE check** (QK-norm + gate + full RoPE, run folder B9, on A100): val FineWeb-Edu **3.4312**, TinyStories 1.7464.
  Partial RoPE version (B7): 3.4351. Difference −0.0039, inside the 0.0058 luck gap → **partial RoPE dropped**.
  Its small help in the four-feature set came with GQA, and it faded during training; at 512-token texts there is no long distance for it to help with.
  **Final Batch 1 design: QK-norm + output gate + full RoPE** (−0.080 vs baseline, 31,991,296 weights).
  It helps for long texts (thousands of tokens), not for more training data.
- **Batch 2, on top of B7:** hybrid layers (6 Gated DeltaNet + 2 full; layers 4 and 8 full) and MTP (optional).
  Judge the hybrid on loss **and** memory as the context grows.
- **Final run:** the winning design on the full 2B tokens, compared with model 7; this is the model for Hugging Face.
- Optional: re-test partial RoPE at 2B if we want certainty (~12 credits).
- Watch in the 2B run: whether B7's lead keeps shrinking (gate = faster early learning) and whether partial RoPE still matters.

## 10. Batch 2: hybrid layers (linear attention) and MTP (A100, 2026-12-18)

Base: QK-norm + output gate + full RoPE, all 8 layers full attention. All speeds on A100, so comparable.

| Design | Layers | Loss | vs base | Tokens/s | Weights | Memory at 512 / 32K tokens |
|---|---|---|---|---|---|---|
| all full (base) | FFFFFFFF | 3.4312 | — | 533K | 31,991,296 | 8 / 512 MB |
| all full + MTP | FFFFFFFF | 3.4228 | −0.0084 | 442K | 35,991,680 | 8 / 512 MB |
| hybrid | LLLFLLLF | 3.4689 | +0.0377 | 328K | 32,077,024 | 2.8 / 129 MB |
| hybrid + MTP | LLLFLLLF | 3.4646 | +0.0334 | 267K | 36,077,408 | 2.8 / 129 MB |
| all linear | LLLLLLLL | 3.6417 | +0.2104 | 294K | 32,105,600 | 1.1 / 1.1 MB |

Loss curves (val FineWeb-Edu):

| Step | all full | all full + MTP | hybrid | hybrid + MTP | all linear |
|---|---|---|---|---|---|
| 50 | 5.826 | 5.893 | 6.656 | 6.712 | 6.725 |
| 100 | 5.060 | 5.046 | 5.685 | 5.696 | 5.695 |
| 300 | 3.916 | 3.890 | 4.059 | 4.064 | 4.126 |
| 500 | 3.585 | 3.566 | 3.638 | 3.619 | 3.804 |
| 763 | 3.431 | 3.423 | 3.469 | 3.465 | 3.642 |

What it showed:

- **Linear layers learn slowly at the start, then catch up.** Hybrid minus all full: +0.625 at step 100 → +0.143 at 300 → +0.052 at 500 → +0.038 at 763.
  The gap was still closing at the end, so with 2B tokens it may get small. At 200M tokens it is a clear loss.
- **Hybrid is a memory feature, like GQA.** At 512-token texts it costs loss (+0.038) and speed (−38%) and saves only ~5 MB.
  It pays off for long texts: 512 → 129 MB at 32K tokens, 4 GB → 1 GB at 262K. That is why Qwen3.5 uses it.
- **A few full layers carry most of the precision.** All linear is +0.210; putting back 2 full layers (hybrid) wins back 82% of that (0.173).
  The sheets are summaries and can't do exact lookups; the full layers can.
- **Linear layers are not faster at short texts.** Their speed advantage needs long texts, where full attention's cost grows with length.
- **MTP: small gain that fades.** All full + MTP minus all full: −0.014 (step 100), −0.027 (300), −0.019 (500), −0.008 (763), inside 1.4× the luck gap at the end.
  On hybrid: −0.004 (luck). Cost: 17% slower training, +4M weights (training only). The same 17% spent on more tokens would very likely buy more.
- **Stability:** no loss spikes except one small one in hybrid + MTP; gradient sizes similar (median 0.23–0.28).
- The logged training loss with MTP on includes 0.3 × the MTP loss (starts near 11, not 9); val loss is the main loss only.
- Speed test of hybrid + MTP on A100: 269K tokens/s, 13.5 GB GPU memory.

Proposed final design: **QK-norm + output gate + full RoPE, all 8 layers full attention, no MTP** (3.4312 at 200M tokens).
Next: train it on the full 2B tokens and compare with model 7 (3.0041 at 2B).

## 11. Final run: QK-norm + output gate + full RoPE on the full 2B tokens (A100, 2026-12-18)

Trained exactly like model 7 (2B tokens, 7,630 steps, 300 warm-up, same learning rate); only the design differs.

| Step | Model 7 FineWeb-Edu | New design | Diff | Model 7 TinyStories | New design |
|---|---|---|---|---|---|
| 250 | 4.4448 | 4.3595 | −0.0853 | 2.6982 | 2.5837 |
| 500 | 3.7879 | 3.6822 | −0.1057 | 2.0870 | 1.9906 |
| 1000 | 3.4663 | 3.3858 | −0.0805 | 1.7856 | 1.7154 |
| 2000 | 3.2734 | 3.2034 | −0.0700 | 1.6173 | 1.5588 |
| 4000 | 3.1223 | 3.0598 | −0.0625 | 1.4877 | 1.4419 |
| 6000 | 3.0363 | 2.9766 | −0.0597 | 1.4114 | 1.3681 |
| 7000 | 3.0126 | 2.9536 | −0.0590 | 1.3898 | 1.3482 |
| 7630 | **3.0041** | **2.9457** | **−0.0584** | **1.3819** | **1.3415** |

- **The gain holds at 10× the training:** −0.058 on FineWeb-Edu, −0.040 on TinyStories (about 10× the 200M-token luck gap).
- **It shrinks, then settles:** −0.106 at step 500 → −0.070 at 2,000 → −0.060 at 6,000 → −0.058 at the end. The last three checks barely move,
  so this is a lasting gain, not only faster early learning. At 200M tokens the gain was −0.080; about 73% of it is left at 2B.
- **Same loss with fewer tokens:** the new design passes model 7's final 3.0041 at about step 5,230 (≈1.37B tokens), about 31% fewer tokens.
  It is roughly 10% slower per token (L4 measurements: baseline 132K vs QK-norm/gate runs 117–125K), so net ≈ 25% less compute for the same loss.
- e^loss: 2.9457 → about 19 tokens "to choose between", model 7 about 20.
- Speed on A100: 534K tokens/s. Model 7's design was never timed on an A100.

Next: benchmarks (same tests as model 7), then the Hugging Face release.

## 12. Benchmarks: new design vs model 7 vs GPT-2 (Colab, 2026-12-18)

Same code, same test data, same GPU for all three. Model 7 and GPT-2 gave exactly the same numbers as the earlier Mac run.

| Test | Model 7 (29.9M) | New design (32.0M) | Change | Noise (about) | GPT-2 (124M) |
|---|---|---|---|---|---|
| TinyStories loss per char | 0.3968 | **0.3849** | −3.0% | small | 0.6221 |
| FineWeb-Edu loss per char | 0.7904 | 0.7748 | −2.0% | small | 0.7191 |
| BLiMP | 76.05% | 76.24% | +0.19 | ±0.2 | 82.51% |
| HellaSwag | 27.91% | 27.58% | −0.33 | ±0.6 | 29.89% |
| LAMBADA | 22.1% | **24.01%** | **+1.91** | ±0.8 | 33.69% |
| PIQA | 58.22% | 58.54% | +0.32 | ±1.6 | 62.51% |
| ARC-Easy | 39.9% | 40.24% | +0.34 | ±1.4 | 40.49% |
| WinoGrande | 50.67% | 51.46% | +0.79 | ±2.0 | 50.43% |

- Clear wins: both loss tests and LAMBADA (+1.9 points, more than 2× the noise; it needs using the context, which attention changes help).
- BLiMP, HellaSwag, PIQA, ARC-Easy, WinoGrande: changes are inside the noise. At 30M these tests sit near random, so a 0.06 loss gain barely moves them.
- 7 of 8 tests better, 1 worse (HellaSwag, within noise). Still well behind GPT-2 (4× bigger, 5× more training data) except TinyStories and WinoGrande.

## 13. Batch 3: Mixture of Experts (A100 + L4, 2026-12-23)

### What MoE changes

- Only the feed-forward part (FFN) of each layer changes. Attention stays the same.
- Dense v2: one SwiGLU with 1408 hidden units; every token uses all of them.
- MoE: the FFN becomes many small SwiGLU **experts**. A small **router** (one 512 × E table) scores every expert for each token,
  the top k are used, and their outputs are mixed with the router's weights (renormalised to sum to 1).
- **Same work per token:** k × expert size = 1408 in every design (M2: 4 × 352). Total weights grow (84M), weights used per token stay 32M.
- **Fine-grained** = more, smaller experts. **Shared expert** = one expert every token always uses, on top of the picked ones.
- Each run trains from scratch: the experts and router are new parts, and the comparison is only fair if both start equal.

### Keeping the experts busy (balance)

Without help, the router sends most tokens to a few experts and the rest never learn.

| Method | How it works | Used in |
|---|---|---|
| Aux loss | extra loss = E × Σ (share of picks × average router probability) per expert; 1.0 when perfectly even. Weight 0.01 | M1–M3 |
| Loss-free bias | one number per expert added to the router scores, used only to choose experts (not for the mixing weights). After each step: busy expert −rate, quiet expert +rate | M4 |

**Two bugs found on CPU before the GPU run:**
- Bias added to the probabilities instead of the scores: every token picked the same experts. Moved to the scores (as in DeepSeek-V3).
- DeepSeek's step 0.001 was too small for 763 steps: 21 of 128 experts dead, one layer stuck on 3 experts. 0.01 was better, **0.03 best**
  (busiest x1.79, 0 dead in the CPU test). Their step fits runs with hundreds of thousands of steps.

### Fairness checks (all on CPU before spending GPU)

- Dense path unchanged: same weights and same loss as the old code.
- MoE output matches a slow token-by-token version (difference about 1e-7); 1 expert = dense SwiGLU exactly.
- Gradients reach the router, all 16 experts and the shared expert.
- Aux loss only in training: train − eval loss on the same batch = 0.0100 (0.01 × 1.0).
- Batch size can't change results: data is drawn in fixed 64-sequence chunks, and val uses the same windows as B9.
- The notebook picks the biggest batch that fits (under 80% of GPU memory) and halves it if memory runs out mid-run.

### Results

| Run | Design | Val FineWeb-Edu | vs M0 | Weights total | Tokens/s (A100) | Busiest / quietest |
|---|---|---|---|---|---|---|
| M0 | dense v2 | 3.4312 | – | 32.0M | 533K | – |
| M1 | 8 experts, pick 2 | 3.3212 | −0.110 | 83.9M | 301K | x2.20 / x0.58 |
| **M2** | **16 experts, pick 4** | **3.3089** | **−0.122** | 84.0M | 227K | x1.77 / x0.56 |
| M3 | 16, pick 3 + 1 shared | 3.3181 | −0.113 | 88.3M | 235K | x1.86 / x0.62 |
| M4 | M3 + loss-free bias | 3.3197 | −0.112 | 88.3M | (L4) | x1.03 / x0.98 |

Loss curves (val FineWeb-Edu):

| Step | M0 dense | M1 | M2 | M3 | M4 | M2 − M0 |
|---|---|---|---|---|---|---|
| 50 | 5.826 | 5.812 | 6.244 | 5.862 | 5.850 | +0.418 |
| 100 | 5.060 | 4.945 | 5.098 | 4.962 | 4.989 | +0.038 |
| 200 | 4.261 | 4.148 | 4.164 | 4.144 | 4.150 | −0.097 |
| 300 | 3.916 | 3.781 | 3.746 | 3.776 | 3.777 | **−0.170** |
| 500 | 3.585 | 3.468 | 3.451 | 3.466 | 3.466 | −0.134 |
| 763 | 3.431 | 3.321 | 3.309 | 3.318 | 3.320 | −0.122 |

What it showed:

- **MoE wins at the same work per token.** All four designs beat dense by 0.11–0.12 (about 20× the luck gap). The extra experts store more,
  and each token only pays for the ones it uses.
- **M2 starts slowest, then leads.** Its 16 small experts are worse at step 50 (+0.42), pass dense by step 150 and pass M1 by step 250.
  Small experts need a few steps before the router knows where to send what.
- **The gap peaks, then shrinks:** −0.170 at step 300 → −0.122 at the end. Part of the gain is faster learning; it may shrink more in a longer run.
- **The shared expert didn't help** (M3 +0.009 vs M2). With 4 slots, one always-on expert leaves only 3 picks. Large models pick 8 or more, so it costs them less.
- **Balance doesn't decide quality here.** M4's near-perfect balance (x1.03) scored the same as M3's x1.86. Aux loss kept every expert alive, and that was enough.
- **TinyStories moved the same way:** 1.746 → 1.638–1.645 in all MoE runs.

### Speed: why MoE is slow at this size

- On the A100, M2 ran at 227K tokens/s vs dense 533K: **about 2.4× slower**.
- Same GPU time as M2's 200M tokens = about 460M dense tokens. The final dense run was at **3.234** there (step 1,750), better than M2's 3.309,
  and that run was still on its 2B learning-rate schedule, so a dense run planned for 460M tokens would likely do even better.
- Speed check on an L4, same M2 model, three ways to compute the experts (same loss and gradients in all three):

| Experts computed as | Tokens/s | vs dense (123–125K) |
|---|---|---|
| loop | 58K | 47% |
| padded | 38K | 31% |
| grouped (`torch._grouped_mm`) | 61K | 49% |

- **The bottleneck is the routing, not the expert math.** Every layer, MoE also scores experts, picks the top k, sorts tokens by expert and
  puts them back. That cost barely depends on the expert size. Our experts are tiny (352 units), so routing costs about as much as the experts.
  Large models have much bigger experts, so the routing share is small there.
- Padded was slowest, most likely because each expert is padded to the busiest one's size, so the uneven load (x1.77) wastes work.
- A 2B-token M2 run ≈ 9.1 h on an L4 (≈25 credits) vs dense 4.4 h (≈12). Not worth it to learn more at this size, so not run.

### Calculations to reuse

| What | Formula | Example |
|---|---|---|
| Expert size | 1408 ÷ (picked + shared) | M2: 1408 ÷ 4 = 352 |
| Weights per expert | 3 tables × width × expert size | 3 × 512 × 352 = 540,672 |
| Extra weights vs dense | layers × (E − picked) × weights per expert | M2: 8 × 12 × 540,672 ≈ 52M (32M → 84M) |
| Router weights | width × E per layer | 512 × 16 × 8 = 65,536 |
| Aux loss when even | E × Σ (1/E × 1/E) = 1.0 | |
| Same-GPU-time tokens | tokens × dense speed ÷ MoE speed | 200M × 533K ÷ 227K ≈ 470M |

### Summary

- **Quality per token: MoE.** −0.122 at the same work per token.
- **Quality per GPU-hour at 30M: dense.** Routing overhead halves the speed, and grouped matmul doesn't fix that.
- Not measured: a dense model with the same total weights (84M). It uses all 84M for every token and would probably beat MoE.
- Next ideas: upcycling (turn trained dense v2 into MoE by copying its FFN into experts), and tool calling as a fine-tune on top of a trained model.
