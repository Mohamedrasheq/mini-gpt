"""
Attention sink check: how much attention each run's heads put on the FIRST token of the text.

Without an output gate, heads that have nothing useful to do tend to park their attention on token 1
(an "attention sink"). With the gate they can turn their answer down instead, so the share should drop.

For every run: load best.pt, read fixed FineWeb-Edu val windows, and average the attention weight on
position 0, over all heads and over query positions 16 and later (the very first positions have few
tokens to choose from, so they would inflate the number).

Run from the mini-gpt folder:
  python experiments/sink.py --data /content/data --exp /content/drive/MyDrive/mini-gpt/exp --runs E1 B4 B6
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import GPT, Config  # noqa: E402  (the experiment model)

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--exp", required=True)
p.add_argument("--runs", nargs="+", required=True)
p.add_argument("--windows", type=int, default=32)
p.add_argument("--skip", type=int, default=16, help="ignore query positions before this")
args = p.parse_args()

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
val = np.memmap(Path(args.data) / "fw_val.bin", dtype=np.uint16, mode="r")

print(f"{'run':5} {'gate':>5} {'avg on token 1':>15}  per layer")
for run in args.runs:
    path = Path(args.exp) / run / "best.pt"
    if not path.exists():
        print(f"{run:5} no best.pt")
        continue
    ck = torch.load(path, map_location=device, weights_only=True)
    cfg = Config(**ck["config"])
    model = GPT(cfg).to(device).eval()
    model.load_state_dict(ck["model"])
    T = cfg.block_size
    starts = np.random.default_rng(0).integers(0, len(val) - T - 1, args.windows)
    for b in model.blocks:
        b.attn.keep_probs = True
    per_layer = torch.zeros(cfg.n_layer)
    with torch.no_grad():
        for i in range(0, args.windows, 8):
            x = torch.from_numpy(np.stack([val[s:s + T].astype(np.int64) for s in starts[i:i + 8]])).to(device)
            model(x)
            for li, b in enumerate(model.blocks):
                per_layer[li] += b.attn.probs[:, :, args.skip:, 0].mean().item() * len(x) / args.windows
    layers = " ".join(f"{v:4.0%}" for v in per_layer)
    print(f"{run:5} {'on' if cfg.attn_gate else 'off':>5} {per_layer.mean().item():15.1%}  {layers}")
