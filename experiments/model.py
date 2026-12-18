"""
Experiment copy of the model 7 code (../model.py stays as released). Each Qwen3.5 idea is a switch in
Config; with every switch off this is exactly model 7. Plan and results: README.md in this folder.
Batch 2 adds Gated DeltaNet linear-attention layers (hybrid) and multi-token prediction (MTP).

The model: a GPT (decoder-only transformer) with the three parts most recent small models use:

  RoPE     positions are added by ROTATING each head's query/key vectors (no position table).
           Works better than a learned position table and adds no parameters.
  SwiGLU   the feed-forward layer uses a gate: (SiLU(x W1) * x W3) W2, instead of GELU(x W1) W2.
           Hidden size 1,408 (about 8/3 x 512) keeps the parameter count close to GELU's 4 x 512.
  RMSNorm  a simpler LayerNorm: only rescales, no mean subtraction and no bias.
No biases in the linear layers; the output layer shares its weights with the word table.

Size (default): 8 layers x 512 wide x 8 heads, 512-token context, 8,192 tokens
  word table 8,192 x 512 = 4.19M | each layer ~3.21M (attention 1.05M + feed-forward 2.16M) | total ~29.9M
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

try:                                    # fast GPU kernel for the linear-attention layers (pip install flash-linear-attention)
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
except Exception:
    chunk_gated_delta_rule = None


@dataclass
class Config:
    vocab_size: int = 8192
    block_size: int = 512
    n_layer: int = 8
    n_head: int = 8
    n_embd: int = 512
    ff_hidden: int = 1408
    rope_base: float = 10000.0
    # experiment switches (all off = the original model 7)
    qk_norm: bool = False      # E1: RMSNorm on each head's q and k before RoPE (as in Qwen3 / Qwen3.5)
    attn_gate: bool = False    # output gate: each head's answer x sigmoid(gate) before the heads are joined
    n_kv_head: int = 0         # GQA: number of K/V sets shared by the heads (0 = one per head, no sharing)
    rope_frac: float = 1.0     # partial RoPE: share of each head that is turned (Qwen3.5: 0.25)
    full_every: int = 1        # hybrid: every Nth layer is full attention, the rest Gated DeltaNet
                               #   1 = all full (model 7) | 4 = layers 4 and 8 full (Qwen3.5's 3:1) | 0 = all linear
    mtp: bool = False          # multi-token prediction: one extra block predicts the token after next
    mtp_weight: float = 0.3    # training loss = main loss + mtp_weight x MTP loss


def rope_tables(head_dim, length, base):
    """cos / sin of the rotation angle for every position and every pair of dimensions."""
    freq = 1.0 / base ** (torch.arange(0, head_dim, 2).float() / head_dim)
    angle = torch.outer(torch.arange(length).float(), freq)          # (length, head_dim/2)
    return angle.cos(), angle.sin()


def rotate(x, cos, sin):
    """Rotate each pair (x1, x2) of a head's vector by its position's angle."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.flatten(-2).type_as(x)


def rotary_dim(c):
    """How many numbers of each head RoPE turns (always an even number)."""
    head_dim = c.n_embd // c.n_head
    return max(2, int(head_dim * c.rope_frac) // 2 * 2)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n_head, self.head_dim = c.n_head, c.n_embd // c.n_head
        self.n_kv = c.n_kv_head or c.n_head
        assert c.n_head % self.n_kv == 0, "n_head must be a multiple of n_kv_head"
        self.c_qk_norm, self.c_gate = c.qk_norm, c.attn_gate
        self.rot = rotary_dim(c)
        self.kv_dim = self.n_kv * self.head_dim
        # one table makes Q (all heads), K and V (n_kv sets each); with no switches on it is model 7's qkv
        self.qkv = nn.Linear(c.n_embd, c.n_embd + 2 * self.kv_dim, bias=False)
        self.proj = nn.Linear(c.n_embd, c.n_embd, bias=False)
        if c.qk_norm:
            self.q_norm, self.k_norm = nn.RMSNorm(self.head_dim), nn.RMSNorm(self.head_dim)
        if c.attn_gate:
            self.gate = nn.Linear(c.n_embd, c.n_embd, bias=False)    # one gate value per number of every head
        self.keep_probs = False                                       # analysis only (sink.py)

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split([C, self.kv_dim, self.kv_dim], dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k, v = (t.view(B, T, self.n_kv, self.head_dim).transpose(1, 2) for t in (k, v))
        if self.c_qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        q, k = self.turn(q, cos[:T], sin[:T]), self.turn(k, cos[:T], sin[:T])
        if self.n_kv != self.n_head:                                  # GQA: heads 1-4 use set 1, heads 5-8 set 2
            k, v = (t.repeat_interleave(self.n_head // self.n_kv, dim=1) for t in (k, v))
        if self.keep_probs:
            s = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            s = s.masked_fill(torch.ones(T, T, dtype=torch.bool, device=x.device).triu(1), float("-inf"))
            self.probs = s.float().softmax(-1)                        # (B, heads, T, T)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        if self.c_gate:
            y = y * torch.sigmoid(self.gate(x)).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))

    def turn(self, x, cos, sin):
        """RoPE on the first `rot` numbers of each head; the rest are left as they are (partial RoPE)."""
        if self.rot == self.head_dim:
            return rotate(x, cos, sin)
        return torch.cat((rotate(x[..., :self.rot], cos, sin), x[..., self.rot:]), dim=-1)


def delta_rule_reference(q, k, v, g, beta):
    """Slow token-by-token Gated DeltaNet: the plain version of what the fast kernel computes.
    Used to check the kernel, and on machines without it.
    q, k, v: (B, T, H, D) with q and k already at length 1 | g (log of the keep amount, <= 0), beta: (B, T, H)"""
    B, T, H, D = q.shape
    q, k, v, g, beta = (t.float() for t in (q, k, v, g, beta))
    q = q * D ** -0.5
    sheet = q.new_zeros(B, H, D, D)                                   # rows: label (k), columns: content (v)
    out = []
    for t in range(T):
        sheet = sheet * g[:, t].exp()[..., None, None]                # fade
        old = torch.einsum("bhk,bhkv->bhv", k[:, t], sheet)          # what the sheet holds under this label
        new = beta[:, t, :, None] * (v[:, t] - old)                  # write only the difference, scaled by beta
        sheet = sheet + torch.einsum("bhk,bhv->bhkv", k[:, t], new)
        out.append(torch.einsum("bhk,bhkv->bhv", q[:, t], sheet))   # read with q
    return torch.stack(out, 1)


@torch.compiler.disable
def delta_rule_fast(q, k, v, g, beta):
    """Same as delta_rule_reference, computed in chunks on the GPU; normalises q and k itself."""
    o, _ = chunk_gated_delta_rule(q.contiguous(), k.contiguous(), v.contiguous(), g.float().contiguous(),
                                  beta.to(q.dtype).contiguous(), use_qk_l2norm_in_kernel=True)
    return o


class LinearAttention(nn.Module):
    """Gated DeltaNet, Qwen3.5's linear-attention layer: each head keeps one fixed-size sheet (head size x head size)
    instead of a list of every earlier token. Steps b1-b7 of the position map. No RoPE."""

    def __init__(self, c):
        super().__init__()
        C = c.n_embd
        self.n_head, self.head_dim = c.n_head, C // c.n_head
        self.qkv = nn.Linear(C, 3 * C, bias=False)                   # b1: q, k, v (every head its own, no sharing)
        self.z = nn.Linear(C, C, bias=False)                         # b1: output gate (used with silu)
        self.ab = nn.Linear(C, 2 * c.n_head, bias=False)             # b1: a (for the fade g) and b (write strength beta)
        self.conv = nn.Conv1d(3 * C, 3 * C, kernel_size=4, groups=3 * C, padding=3, bias=False)  # b2: last 3 tokens
        self.A_log = nn.Parameter(torch.log(torch.empty(c.n_head).uniform_(1, 16)))
        self.dt_bias = nn.Parameter(torch.ones(c.n_head))
        self.out_norm = nn.RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(C, C, bias=False)

    def forward(self, x, cos=None, sin=None):
        B, T, C = x.shape
        H, D = self.n_head, self.head_dim
        qkv = self.conv(self.qkv(x).transpose(1, 2))[..., :T].transpose(1, 2)   # causal: token t sees t-3..t
        q, k, v = F.silu(qkv).view(B, T, 3, H, D).unbind(2)                    # b3: split into heads
        a, b = self.ab(x).float().split(H, dim=-1)
        beta = b.sigmoid()                                                       # write strength, 0 to 1
        g = -self.A_log.float().exp() * F.softplus(a + self.dt_bias)            # log of the keep amount (<= 0)
        if x.is_cuda:
            if chunk_gated_delta_rule is None:
                raise RuntimeError("linear layers need the fast kernel: pip install flash-linear-attention")
            y = delta_rule_fast(q, k, v, g, beta)                                # b4-b6 on the GPU
        else:
            y = delta_rule_reference(F.normalize(q, dim=-1), F.normalize(k, dim=-1), v, g, beta)
        y = self.out_norm(y.to(x.dtype)) * F.silu(self.z(x).view(B, T, H, D))   # b7: norm x silu(z)
        return self.out_proj(y.reshape(B, T, C))


class SwiGLU(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.w1 = nn.Linear(c.n_embd, c.ff_hidden, bias=False)       # gate (goes through Swish / SiLU)
        self.w3 = nn.Linear(c.n_embd, c.ff_hidden, bias=False)       # value
        self.w2 = nn.Linear(c.ff_hidden, c.n_embd, bias=False)       # back to model width

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, c, full=True):
        super().__init__()
        self.norm1, self.attn = nn.RMSNorm(c.n_embd), (Attention(c) if full else LinearAttention(c))
        self.norm2, self.ff = nn.RMSNorm(c.n_embd), SwiGLU(c)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.norm1(x), cos, sin)
        return x + self.ff(self.norm2(x))


class GPT(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.tok_emb = nn.Embedding(c.vocab_size, c.n_embd)
        self.blocks = nn.ModuleList(Block(c, full=self.is_full(c, i)) for i in range(c.n_layer))
        self.norm = nn.RMSNorm(c.n_embd)
        self.head = nn.Linear(c.n_embd, c.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight                       # weight tying
        if c.mtp:                                                    # MTP block (one full-attention layer), shares the head
            self.mtp_norm_h, self.mtp_norm_e = nn.RMSNorm(c.n_embd), nn.RMSNorm(c.n_embd)
            self.mtp_fc = nn.Linear(2 * c.n_embd, c.n_embd, bias=False)
            self.mtp_block = Block(c, full=True)
            self.mtp_norm = nn.RMSNorm(c.n_embd)
        cos, sin = rope_tables(rotary_dim(c), c.block_size, c.rope_base)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init)
        for name, p in self.named_parameters():                     # smaller start for residual outputs
            if name.endswith(("proj.weight", "w2.weight")):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * c.n_layer))

    @staticmethod
    def is_full(c, i):
        """Layer i (0-based) is full attention when (i + 1) is a multiple of full_every."""
        return c.full_every > 0 and (i + 1) % c.full_every == 0

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, targets=None):
        x = self.tok_emb(idx)
        for b in self.blocks:
            x = b(x, self.cos, self.sin)
        logits = self.head(self.norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.view(-1))
            if self.c.mtp and self.training:                         # only in training: val loss stays the main loss
                e = self.tok_emb(targets)                            # embedding of the next token (t+1)
                m = self.mtp_fc(torch.cat((self.mtp_norm_h(x), self.mtp_norm_e(e)), dim=-1))
                m = self.mtp_block(m, self.cos, self.sin)
                lm = self.head(self.mtp_norm(m))[:, :-1]             # position t predicts token t+2
                mtp_loss = F.cross_entropy(lm.float().reshape(-1, lm.size(-1)), targets[:, 1:].reshape(-1))
                loss = loss + self.c.mtp_weight * mtp_loss
        return logits, loss


if __name__ == "__main__":
    m = GPT(Config())
    total = sum(p.numel() for p in m.parameters())
    emb = m.tok_emb.weight.numel()
    print(f"parameters: {total:,} | word table {emb:,} ({emb / total:.0%}) | layers {total - emb:,}")
    x = torch.randint(0, 8192, (2, 64))
    logits, loss = m(x, x)
    print(f"output {tuple(logits.shape)} | starting loss {loss.item():.2f} (random guess = ln 8192 = {math.log(8192):.2f})")
