"""
Convert the released mini-gpt-30m to ONNX so it can run in the browser (onnxruntime-web).

Usage:
  .venv/bin/python export_onnx.py

Writes hf_release/onnx/model.onnx (float32, no shrinking: 8-bit made the text noticeably worse,
perplexity 14.0 -> about 16, so the demo uses the full-size model).
The ONNX model takes token ids (1 x T, T <= 512) and returns the scores for the NEXT token only
(1 x 8192), which is all that text generation needs.

Checks (on held-out text the model never trained on: FineWeb file 013 + TinyStories validation):
  1. same next-token scores as PyTorch, for many lengths from 1 to 512
  2. loss / perplexity of PyTorch vs ONNX (lower = better)
  3. speed: time to write 100 tokens with onnxruntime on this CPU
"""

import copy
import json
import math
import os
import sys
import time

import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq
import torch

sys.path.insert(0, "hf_release")
from generate import load  # noqa: E402  (the released loader)

OUT = "hf_release/onnx"
FULL = f"{OUT}/model.onnx"
torch.manual_seed(0)

model, tok = load("hf_release")
model = model.cpu().eval()
T_MAX = model.c.block_size


class NextToken(torch.nn.Module):
    """ids (1 x T) -> scores for the next token (1 x vocab)."""
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, ids):
        return self.m(ids)[0][:, -1]


class PlainRMSNorm(torch.nn.Module):
    """Same math as nn.RMSNorm, written out (the older exporter has no rms_norm)."""
    def __init__(self, norm):
        super().__init__()
        self.weight = norm.weight
        self.eps = norm.eps if norm.eps is not None else torch.finfo(torch.float32).eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def plain_norms(m):
    for name, child in m.named_children():
        if isinstance(child, torch.nn.RMSNorm):
            setattr(m, name, PlainRMSNorm(child))
        else:
            plain_norms(child)
    return m


# 1. Export (older TorchScript exporter: the new dynamo one fails on Python 3.14)
os.makedirs(OUT, exist_ok=True)
sample = torch.tensor([tok.encode("The water cycle is one of the main")])
torch.onnx.export(
    NextToken(plain_norms(copy.deepcopy(model))).eval(), (sample,), FULL,
    input_names=["input_ids"], output_names=["logits"],
    dynamic_axes={"input_ids": {1: "sequence_length"}},
    opset_version=17, dynamo=False,
)
model.eval()

print(f"{FULL}: {os.path.getsize(FULL) / 1e6:.1f} MB")
sessions = {"onnx": ort.InferenceSession(FULL)}

# Held-out text
fw = pq.read_table("data/fineweb/raw/fw_013.parquet", columns=["text"]).slice(0, 300).column("text").to_pylist()
st = open("data/tinystories/val.txt", encoding="utf-8").read(400_000).split("<|endoftext|>")[:300]
ids = tok.encode("<|endoftext|>".join(fw + st))
rng = np.random.default_rng(0)

# Check 1: same scores for many lengths
print("\nCheck 1: next-token scores vs PyTorch")
worst = {k: 0.0 for k in sessions}
same_top = {k: 0 for k in sessions}
lengths = [1, 2, 3, 7, 16, 63, 128, 255, 256, 400, 511, 512] + rng.integers(1, T_MAX + 1, 28).tolist()
for L in lengths:
    s = int(rng.integers(0, len(ids) - L))
    x = np.array([ids[s:s + L]], dtype=np.int64)
    with torch.no_grad():
        ref = model(torch.from_numpy(x))[0][0, -1].numpy()
    for k, sess in sessions.items():
        out = sess.run(["logits"], {"input_ids": x})[0][0]
        worst[k] = max(worst[k], float(np.abs(out - ref).max()))
        same_top[k] += int(out.argmax() == ref.argmax())
for k in sessions:
    print(f"  {k:6s} lengths {len(lengths)} | same top token {same_top[k]}/{len(lengths)} | max score diff {worst[k]:.4f}")

# Check 2: loss / perplexity on held-out text (predict the last token of 1,000 random windows)
print("\nCheck 2: loss on held-out text (1,000 windows of 256 tokens)")
starts = rng.integers(0, len(ids) - 257, 1000)
losses = {"pytorch": [], **{k: [] for k in sessions}}
for s in starts:
    x, y = np.array([ids[s:s + 256]], dtype=np.int64), ids[s + 256]
    with torch.no_grad():
        ref = model(torch.from_numpy(x))[0][0, -1].numpy()
    outs = {"pytorch": ref, **{k: sess.run(["logits"], {"input_ids": x})[0][0] for k, sess in sessions.items()}}
    for k, o in outs.items():
        o = o.astype(np.float64)
        losses[k].append(np.log(np.exp(o - o.max()).sum()) + o.max() - o[y])
for k, v in losses.items():
    print(f"  {k:8s} loss {np.mean(v):.4f} | perplexity {math.exp(np.mean(v)):.2f}")

# Check 3: speed (re-reads the whole text each step, like the page will)
print("\nCheck 3: speed, 100 new tokens after a 10-token start (no KV cache)")
for k, sess in sessions.items():
    x = tok.encode("Once upon a time, there was a little")
    t0 = time.time()
    for _ in range(100):
        logits = sess.run(["logits"], {"input_ids": np.array([x[-T_MAX:]], dtype=np.int64)})[0][0]
        x.append(int(logits.argmax()))
    print(f"  {k:6s} {time.time() - t0:.2f} s  ({100 / (time.time() - t0):.0f} tokens/s)")
print("\nGreedy sample (ONNX):", json.dumps(tok.decode(x)))
