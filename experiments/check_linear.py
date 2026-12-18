"""
Batch 2 check, run on the Colab GPU before any training. Stops with an error if anything is wrong.

1. The fast linear-attention kernel (flash-linear-attention) gives the same answer and the same
   gradients as the slow token-by-token version in model.py (delta_rule_reference).
2. All four Batch 2 designs build, run forward and backward, and every weight gets a gradient.

Run from the mini-gpt folder: python experiments/check_linear.py
"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import GPT, Config, chunk_gated_delta_rule, delta_rule_fast, delta_rule_reference  # noqa: E402

assert torch.cuda.is_available(), "needs a GPU runtime"
assert chunk_gated_delta_rule is not None, "flash-linear-attention is not installed"
torch.backends.cuda.matmul.allow_tf32 = False
torch.manual_seed(0)
dev = "cuda"

# ---------------------------------------------------------------- 1. kernel vs plain version
B, T, H, D = 2, 200, 4, 64
q, k, v = (torch.randn(B, T, H, D, device=dev, requires_grad=True) for _ in range(3))
a = torch.randn(B, T, H, device=dev)
g = (-torch.rand(H, device=dev) * 2 * F.softplus(a)).requires_grad_()       # log keep amount, <= 0
beta = torch.rand(B, T, H, device=dev, requires_grad=True)

ref = delta_rule_reference(F.normalize(q, dim=-1), F.normalize(k, dim=-1), v, g, beta)
fast = delta_rule_fast(q, k, v, g, beta).float()
out_diff = (ref - fast).abs().max().item()

w = torch.randn_like(ref)
grads_ref = torch.autograd.grad((ref * w).sum(), (q, k, v, g, beta))
grads_fast = torch.autograd.grad((fast * w).sum(), (q, k, v, g, beta))
grad_diff = max(((x - y).abs().max() / (x.abs().max() + 1e-6)).item() for x, y in zip(grads_ref, grads_fast))

print(f"kernel vs plain version: largest output difference {out_diff:.2e} | largest gradient difference {grad_diff:.2e}")
assert out_diff < 2e-2, "the fast kernel does not match the plain version (output)"
assert grad_diff < 5e-2, "the fast kernel does not match the plain version (gradients)"

# ---------------------------------------------------------------- 2. the four designs
base = dict(qk_norm=True, attn_gate=True)
designs = {
    "base: all full (QK-norm + gate + full RoPE)": dict(base),
    "hybrid (6 linear + 2 full)": dict(base, full_every=4),
    "all linear (8 linear)": dict(base, full_every=0),
    "all full + MTP": dict(base, mtp=True),
    "hybrid + MTP": dict(base, full_every=4, mtp=True),
}
x = torch.randint(0, 8192, (4, 512), device=dev)
for name, kw in designs.items():
    torch.manual_seed(0)
    cfg = Config(**kw)
    m = GPT(cfg).to(dev).train()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, loss = m(x, x)
    loss.backward()
    missing = [n for n, p in m.named_parameters() if p.grad is None]
    layers = "".join("F" if GPT.is_full(cfg, i) else "L" for i in range(cfg.n_layer))
    n = sum(p.numel() for p in m.parameters())
    print(f"{name:44} layers {layers} | weights {n:,} | loss {loss.item():.2f} | no gradient: {missing or 'none'}")
    assert not missing and torch.isfinite(loss), f"{name}: broken"

print("\nAll checks passed.")
