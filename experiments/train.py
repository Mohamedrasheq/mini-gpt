"""
Experiment copy of ../train.py: same training, plus switches for the experiments (README.md here).
Run it from the mini-gpt folder: python experiments/train.py ...

Train the ~30M model (model.py) on the FineWeb-Edu + TinyStories mix (prepare_data.py).

Made for one NVIDIA GPU (e.g. a Colab GPU runtime); also runs on an Apple GPU or the CPU for small tests.
  - 16-bit math (bf16) on GPUs that support it; the master weights stay 32-bit
  - each batch: ~90% FineWeb-Edu sequences, ~10% TinyStories sequences
  - 262,144 tokens per step (micro-batches x gradient accumulation); steps = training tokens / that
  - --micro 0 (default on NVIDIA GPUs): picks the biggest micro-batch that fits in GPU memory, and halves it
    if it ever runs out of memory. The data each step sees does NOT depend on the micro-batch size
    (it is drawn in fixed chunks of 64 sequences, exactly as the earlier runs drew it), so results stay
    comparable with the earlier runs whatever size is picked. Val loss always uses the same 64-sequence windows.
  - MoE runs (--n_expert > 0): logs each expert's share of the picks at every val check
  - warm-up then cosine learning rate, AdamW (weight decay on 2D weights only), gradient clip 1.0
  - checks val loss (FineWeb-Edu and TinyStories) every 250 steps, keeps best.pt
  - saves a full checkpoint (model + optimizer + step) every 500 steps: if Colab disconnects,
    run the same command again and it continues from the last checkpoint

Run:
  python train.py --data /content/data --out /content/drive/MyDrive/mini-gpt/model7
  python train.py --data ... --out ... --speed_test     # 30 steps: speed and full-run time estimate
  python train.py --smoke                               # tiny model + quick data (prepare_data.py --quick)
"""

import argparse
import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path

import sys

import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parent.parent))   # ../tokenizer.py (model.py here wins)
from model import GPT, Config, expert_size
from tokenizer import Tokenizer

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/fineweb")
p.add_argument("--out", default="experiments/results/run")
p.add_argument("--tokenizer", default="data/tokenizer_8k.json")
p.add_argument("--tokens", type=float, default=0, help="training tokens (default: all in the train files)")
p.add_argument("--batch_tokens", type=int, default=262_144)
p.add_argument("--micro", type=int, default=-1, help="sequences per micro-batch; 0 = auto (fill the GPU); default: auto on NVIDIA, 64 elsewhere")
p.add_argument("--data_chunk", type=int, default=64, help="sequences drawn per chunk (64 = same data order as the earlier runs)")
p.add_argument("--eval_micro", type=int, default=64, help="sequences per val batch (64 = same val windows as the earlier runs)")
p.add_argument("--mem_target", type=float, default=0.80, help="auto micro: use at most this share of GPU memory")
p.add_argument("--device", default="", help="cuda / mps / cpu (default: best available)")
p.add_argument("--skip_done", type=int, default=1, help="1 = do nothing if this run already finished (history.json exists)")
p.add_argument("--lr", type=float, default=1.5e-3)
p.add_argument("--min_lr", type=float, default=1.5e-4)
p.add_argument("--warmup", type=int, default=300)
p.add_argument("--stories_share", type=float, default=0.10)
p.add_argument("--eval_every", type=int, default=250)
p.add_argument("--eval_batches", type=int, default=20)
p.add_argument("--save_every", type=int, default=500)
p.add_argument("--sample_every", type=int, default=1000)
p.add_argument("--compile", type=int, default=-1, help="1/0; default: on for NVIDIA GPUs")
p.add_argument("--speed_test", action="store_true")
p.add_argument("--units_per_hour", type=float, default=0, help="speed test: also estimate cloud cost (units per hour)")
p.add_argument("--smoke", action="store_true")
p.add_argument("--steps", type=int, default=0, help="stop after this many steps (testing)")
# experiment switches (see README.md); all off = the original model 7
p.add_argument("--seed", type=int, default=1337, help="change it to measure run-to-run noise")
p.add_argument("--qk_norm", type=int, default=0, help="E1: 1 = RMSNorm on q and k in every head")
p.add_argument("--attn_gate", type=int, default=0, help="1 = sigmoid output gate on every head's answer")
p.add_argument("--n_kv_head", type=int, default=0, help="GQA: K/V sets shared by the heads (0 = no sharing)")
p.add_argument("--rope_frac", type=float, default=1.0, help="partial RoPE: share of each head turned (e.g. 0.25)")
p.add_argument("--full_every", type=int, default=1, help="hybrid: every Nth layer full attention (1 all full, 4 Qwen 3:1, 0 all linear)")
p.add_argument("--mtp", type=int, default=0, help="1 = add the MTP block (predicts the token after next)")
p.add_argument("--mtp_weight", type=float, default=0.3, help="weight of the MTP loss in training")
p.add_argument("--n_expert", type=int, default=0, help="MoE: routed experts per layer (0 = dense feed-forward)")
p.add_argument("--top_k", type=int, default=2, help="MoE: routed experts each token uses")
p.add_argument("--n_shared", type=int, default=0, help="MoE: always-on shared experts")
p.add_argument("--balance", default="aux", choices=["aux", "bias"], help="MoE balancing: aux loss or loss-free bias")
p.add_argument("--aux_weight", type=float, default=0.01, help="MoE: weight of the aux loss")
p.add_argument("--bias_rate", type=float, default=1e-3, help="MoE: loss-free bias step per optimizer step")
p.add_argument("--expert_impl", default="loop", choices=["loop", "padded", "grouped"],
               help="MoE: how experts are computed (same math): loop (M1-M4), padded, grouped (fastest if supported)")
args = p.parse_args()

if args.skip_done and not args.speed_test and not args.steps and not args.smoke and (Path(args.out) / "history.json").exists():
    print(f"{args.out}: already finished (history.json exists), skipping. Delete history.json to train again.")
    sys.exit(0)

if args.smoke:                                   # tiny everything: a quick check of the whole code path
    args.data, args.out = "data/fineweb/quick", "experiments/results/smoke_test"
    args.tokenizer = "data/tokenizer_8k_quick.json"
    args.batch_tokens, args.micro, args.warmup = 8 * 128 * 2, (args.micro if args.micro >= 0 else 8), 5
    args.data_chunk, args.eval_micro = 8, 8
    args.eval_every, args.eval_batches, args.save_every, args.sample_every = 10, 4, 10, 20
    args.steps = args.steps or 30
    cfg = Config(block_size=128, n_layer=2, n_head=4, n_embd=128, ff_hidden=352)
else:
    cfg = Config()
cfg.qk_norm, cfg.attn_gate = bool(args.qk_norm), bool(args.attn_gate)
cfg.n_kv_head, cfg.rope_frac = args.n_kv_head, args.rope_frac
cfg.full_every, cfg.mtp, cfg.mtp_weight = args.full_every, bool(args.mtp), args.mtp_weight
cfg.n_expert, cfg.top_k, cfg.n_shared = args.n_expert, args.top_k, args.n_shared
cfg.balance, cfg.aux_weight, cfg.bias_rate = args.balance, args.aux_weight, args.bias_rate
cfg.expert_impl = args.expert_impl

device = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
if args.micro < 0:
    args.micro = 0 if device == "cuda" else 64
use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
if device == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
compile_model = args.compile == 1 or (args.compile == -1 and device == "cuda")

data = Path(args.data)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
fw = {s: np.memmap(data / f"fw_{s}.bin", dtype=np.uint16, mode="r") for s in ("train", "val")}
st = {s: np.memmap(data / f"st_{s}.bin", dtype=np.uint16, mode="r") for s in ("train", "val")}
tok = Tokenizer.load(args.tokenizer)
assert tok.vocab_size == cfg.vocab_size, f"tokenizer has {tok.vocab_size} pieces, model expects {cfg.vocab_size}"

T = cfg.block_size
step_seqs = args.batch_tokens // T                              # sequences per optimizer step (512)
assert step_seqs * T == args.batch_tokens and step_seqs % args.data_chunk == 0, "batch_tokens must be whole chunks"
step_tokens = step_seqs * T
train_tokens = args.tokens or (len(fw["train"]) + len(st["train"]))
max_steps = math.ceil(train_tokens / step_tokens)
log_file = None if args.speed_test else open(out / "train.log", "a")   # a speed test leaves no log


def log(msg):
    print(msg, flush=True)
    if log_file:
        log_file.write(msg + "\n")
        log_file.flush()


def rows(arr, starts):
    x = torch.from_numpy(np.stack([arr[i:i + T + 1].astype(np.int64) for i in starts]))
    return x[:, :-1].contiguous(), x[:, 1:].contiguous()


def get_chunk(rng, n):
    """n sequences: each comes from TinyStories with probability stories_share (same draws as the earlier runs)."""
    from_st = rng.random(n) < args.stories_share
    parts = []
    for src, k in ((st["train"], int(from_st.sum())), (fw["train"], int((~from_st).sum()))):
        if k:
            parts.append(rows(src, rng.integers(0, len(src) - T - 1, k)))
    return torch.cat([a for a, _ in parts]), torch.cat([b for _, b in parts])


def get_step(rng):
    """All sequences of one optimizer step, drawn chunk by chunk (independent of the micro-batch size)."""
    chunks = [get_chunk(rng, args.data_chunk) for _ in range(step_seqs // args.data_chunk)]
    return torch.cat([a for a, _ in chunks]), torch.cat([b for _, b in chunks])


def to_device(t):
    return t.pin_memory().to(device, non_blocking=True) if device == "cuda" else t.to(device)


def autocast():
    return torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else torch.autocast(device, enabled=False)


@torch.no_grad()
def evaluate(model):
    """Average loss on the same fixed val windows every time (comparable between checks)."""
    model.eval()
    res = {}
    for name, arr in (("fineweb", fw["val"]), ("stories", st["val"])):
        rng = np.random.default_rng(0)
        losses = []
        for _ in range(args.eval_batches):
            x, y = rows(arr, rng.integers(0, len(arr) - T - 1, args.eval_micro))
            with autocast():
                _, loss = model(x.to(device), y.to(device))
            losses.append(loss.item())
        res[name] = sum(losses) / len(losses)
    model.train()
    return res


@torch.no_grad()
def sample(model, start, n=120, temperature=0.8, top_k=50):
    model.eval()
    idx = torch.tensor([tok.encode(start)], device=device)
    for _ in range(n):
        with autocast():
            logits, _ = model(idx[:, -T:])
        logits = logits[:, -1].float() / temperature
        v, _ = torch.topk(logits, top_k)
        logits[logits < v[:, [-1]]] = -float("inf")
        nxt = torch.multinomial(torch.softmax(logits, -1), 1)
        if nxt.item() == tok.eot:
            break
        idx = torch.cat([idx, nxt], 1)
    model.train()
    return tok.decode(idx[0].tolist())


def lr_at(step):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    t = min(1.0, (step - args.warmup) / max(1, max_steps - args.warmup))
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * t))


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)                        # never leaves a half-written file


# ---------------------------------------------------------------- model, optimizer, resume
torch.manual_seed(args.seed)
model = GPT(cfg).to(device)
n_params = sum(q.numel() for q in model.parameters())
decay = [q for q in model.parameters() if q.dim() >= 2]
no_decay = [q for q in model.parameters() if q.dim() < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                        lr=args.lr, betas=(0.9, 0.95), eps=1e-8, fused=device == "cuda")

step, best, history = 0, float("inf"), {"evals": [], "config": asdict(cfg), "args": vars(args)}
ckpt_path = out / "ckpt.pt"
if ckpt_path.exists() and not args.speed_test:
    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["opt"])
    step, best, history = ck["step"], ck["best"], ck["history"]
    log(f"Resumed from step {step:,} (best FineWeb val so far {best:.4f})")
rng = np.random.default_rng(args.seed + step)         # different batches after a resume

def reset_moe_counts():
    for m in model.moe_layers():
        m.load.zero_()
        m.step_load.zero_()


def smaller_micro(m):
    """The next smaller micro-batch size that splits a step evenly."""
    return max(d for d in range(1, m) if step_seqs % d == 0)


def auto_micro():
    """Biggest micro-batch (a divisor of the step) whose forward + backward stays under mem_target of the GPU.
    Measured on the uncompiled model, which needs more memory than the compiled one, so it is on the safe side."""
    total = torch.cuda.get_device_properties(0).total_memory
    adam = 2 * 4 * n_params                                  # AdamW keeps 2 extra 32-bit numbers per weight
    probe_rng = np.random.default_rng(999)                   # does not touch the training data order
    for m in sorted((d for d in range(1, step_seqs + 1) if step_seqs % d == 0), reverse=True):
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            x, y = (to_device(t) for t in get_chunk(probe_rng, m))
            with autocast():
                _, loss = model(x, y)
            loss.backward()
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() + adam
            fits = peak < args.mem_target * total
        except torch.cuda.OutOfMemoryError:
            peak, fits = None, False
        model.zero_grad(set_to_none=True)
        x = y = loss = None
        torch.cuda.empty_cache()
        print(f"  micro {m:>4}: " + (f"{peak / 1e9:5.1f} GB of {total / 1e9:.1f} GB" if peak else "out of memory")
              + ("  <- picked" if fits else ""), flush=True)
        if fits:
            reset_moe_counts()
            return m
    raise RuntimeError("even micro-batch 1 does not fit in GPU memory")


if args.micro == 0:
    print("Picking the micro-batch size for this GPU:", flush=True)
    args.micro = auto_micro()
assert step_seqs % args.micro == 0, f"--micro must divide {step_seqs}"

if compile_model:
    import torch._dynamo
    torch._dynamo.config.automatic_dynamic_shapes = False    # train and val batch sizes each get their own fixed graph
run = torch.compile(model) if compile_model else model
log(f"layers: {''.join('F' if GPT.is_full(cfg, i) else 'L' for i in range(cfg.n_layer))} (F full, L linear) | MTP: {cfg.mtp}")
if cfg.n_expert:
    log(f"MoE: {cfg.n_expert} experts x {expert_size(cfg)} units, top {cfg.top_k}, shared {cfg.n_shared}, balance {cfg.balance}, experts computed: {cfg.expert_impl}"
        f" | units per token {expert_size(cfg) * (cfg.top_k + cfg.n_shared)} (dense: {cfg.ff_hidden})")
log(f"device {device} | 16-bit (bf16): {use_bf16} | compiled: {compile_model} | parameters {n_params:,}")
log(f"train tokens {train_tokens:,} (FineWeb-Edu {len(fw['train']):,} + TinyStories {len(st['train']):,}) | "
    f"{step_tokens:,} tokens per step ({args.micro} x {T} x {step_seqs // args.micro} accumulation) | {max_steps:,} steps")


def usage_note(rec):
    """Adds the experts' share of the picks to a val record and returns a short summary line."""
    usage = model.expert_usage()
    if not usage or not any(sum(r) for r in usage):
        return ""
    rec["usage"] = usage
    even = 1 / cfg.n_expert
    busiest = max(max(r) for r in usage) / even
    quietest = min(min(r) for r in usage) / even
    dead = sum(v < 0.1 * even for r in usage for v in r)
    return f" | experts: busiest x{busiest:.2f} of even, quietest x{quietest:.2f}, dead {dead}"

# ---------------------------------------------------------------- training loop
stop = max_steps if not args.steps else min(max_steps, args.steps)
if args.speed_test:
    stop = step + 30
t_last, tok_since, speed_log = time.time(), 0, []
while step < stop:
    if step % args.eval_every == 0 and not args.speed_test:
        ev = evaluate(run)
        rec = {"step": step, **ev}
        note = usage_note(rec)
        history["evals"].append(rec)
        mark = ""
        if ev["fineweb"] < best:
            best = ev["fineweb"]
            save(out / "best.pt", {"model": model.state_dict(), "config": asdict(cfg), "step": step, "val": ev})
            mark = "  <- best, saved"
        log(f"  eval step {step:,}: val FineWeb-Edu {ev['fineweb']:.4f} | val TinyStories {ev['stories']:.4f}{mark}{note}")
    if step % args.sample_every == 0 and step > 0 and not args.speed_test:
        log("  sample: " + sample(model, "The").replace("\n", " ")[:400])
    if step % args.save_every == 0 and step > 0 and not args.speed_test:
        save(ckpt_path, {"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                         "best": best, "history": history})

    lr = lr_at(step)
    for g in opt.param_groups:
        g["lr"] = lr
    xs, ys = get_step(rng)
    while True:                                  # retried with a smaller micro-batch if the GPU runs out of memory
        try:
            accum = step_seqs // args.micro
            total = 0.0
            for i in range(accum):
                part = slice(i * args.micro, (i + 1) * args.micro)
                x, y = to_device(xs[part]), to_device(ys[part])
                with autocast():
                    _, loss = run(x, y)
                (loss / accum).backward()
                total += loss.item() / accum
            break
        except torch.cuda.OutOfMemoryError:
            x = y = loss = None
            opt.zero_grad(set_to_none=True)
            reset_moe_counts()
            torch.cuda.empty_cache()
            if args.micro == 1:
                raise
            new = smaller_micro(args.micro)
            log(f"  out of GPU memory at micro-batch {args.micro}: retrying this step with {new}")
            args.micro = new
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    opt.zero_grad(set_to_none=True)
    model.update_bias()                          # MoE loss-free balancing (no-op otherwise)
    step += 1
    tok_since += step_tokens

    if step % 10 == 0 or step == stop:
        if device == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t_last
        speed = tok_since / dt
        speed_log.append(speed)
        left = (max_steps - step) * step_tokens / speed
        log(f"step {step:>6,}/{max_steps:,} | loss {total:.4f} | lr {lr:.2e} | grad norm {norm:.2f} | "
            f"{speed / 1e3:,.0f}K tokens/s | about {left / 3600:.1f} h left")
        t_last, tok_since = time.time(), 0

if args.speed_test:
    speed = float(np.median(speed_log[1:] or speed_log))        # skip the first (compile / warm-up)
    hours = train_tokens / speed / 3600
    mem = f" | GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB" if device == "cuda" else ""
    impls = sorted({m.impl for m in model.moe_layers()})          # what actually ran ("grouped" may have fallen back)
    log(f"\nSPEED TEST: {speed / 1e3:,.0f}K tokens/s{mem}" + (f" | experts computed: {', '.join(impls)}" if impls else ""))
    cost = f" = about {hours * args.units_per_hour:.0f} units at {args.units_per_hour}/hour" if args.units_per_hour else ""
    log(f"Full run ({train_tokens / 1e9:.2f}B tokens): about {hours:.1f} h{cost}")
else:
    ev = evaluate(run)
    rec = {"step": step, **ev}
    note = usage_note(rec)
    history["evals"].append(rec)
    if ev["fineweb"] < best:
        best = ev["fineweb"]
        save(out / "best.pt", {"model": model.state_dict(), "config": asdict(cfg), "step": step, "val": ev})
    if speed_log:                                # this session's speed (median, first reading skipped) and memory
        history["tokens_per_s"] = float(np.median(speed_log[1:] or speed_log))
    if device == "cuda":
        history["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        history["gpu"] = torch.cuda.get_device_name(0)
    history["micro"] = args.micro
    save(ckpt_path, {"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                     "best": best, "history": history})
    (out / "history.json").write_text(json.dumps(history, indent=2))
    log(f"Stopped at step {step:,}. Final val FineWeb-Edu {ev['fineweb']:.4f} | TinyStories {ev['stories']:.4f} "
        f"| best FineWeb-Edu {best:.4f}{note}")
    log("sample: " + sample(model, "The").replace("\n", " ")[:400])
