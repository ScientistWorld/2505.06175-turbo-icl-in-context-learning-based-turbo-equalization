"""Pre-training of the ICL soft equalizer (paper Sec. V), vectorized on the GPU.

Data generation (Sec. V-A): a fixed pool of N_train tasks tau = {H, sigma^2, B}
is drawn once (H ~ CN(0, I), sigma^2 ~ U[1e-3, 1], B uniform on a set of ADC
resolutions). Each training prompt picks a task uniformly from the pool and
holds T_train query/answer pairs: for every pair and transmit antenna a prior
PMF p ~ Dir(1_M) is drawn, the symbol is drawn from p, and the received vector
is y = Q_B(H x + n). Query tokens are [Re y, Im y, p], answer tokens
[Re x, Im x, 0].

Optimization (Sec. V-B): weighted cross-entropy on every query position with
w_j = log(1 + lambda j) / sum_j' log(1 + lambda j'), lambda = 0.5, AdamW with
a cosine-annealed learning rate (linear warm-up to the peak).

Training is resumable: a state file is written every --save-every steps.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import ICLEqualizer, parameter_count  # noqa: E402


def constellation(modulation: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Gray-labelled, unit-energy constellation (the same points and labels the evaluator uses)."""
    if modulation == 4:
        vals = torch.tensor([1 + 1j, -1 + 1j, -1 - 1j, 1 - 1j], dtype=torch.complex64)
        bits = torch.tensor([[0, 0], [0, 1], [1, 1], [1, 0]])
    elif modulation == 16:
        gray2 = [(0, 0), (0, 1), (1, 1), (1, 0)]
        levels = [-3.0, -1.0, 1.0, 3.0]
        v, b = [], []
        for i, ib in enumerate(gray2):
            for q, qb in enumerate(gray2):
                v.append(complex(levels[i], levels[q]))
                b.append((*ib, *qb))
        vals = torch.tensor(v, dtype=torch.complex64)
        bits = torch.tensor(b)
    else:
        raise ValueError(f"unsupported modulation {modulation}")
    vals = vals / torch.sqrt(torch.mean(torch.abs(vals) ** 2))
    return vals, bits


class TaskPool:
    def __init__(self, args, device, gen: torch.Generator):
        n, nt, nr = args.task_pool, args.nt, args.nr
        hr = torch.randn(n, nr, nt, generator=gen, device=device)
        hi = torch.randn(n, nr, nt, generator=gen, device=device)
        self.h = torch.complex(hr, hi) / math.sqrt(2.0)
        self.sigma2 = args.sigma2_min + (args.sigma2_max - args.sigma2_min) * torch.rand(n, generator=gen, device=device)
        self.bits = torch.randint(args.bits_min, args.bits_max + 1, (n,), generator=gen, device=device)
        self.n = n


def quantize(v: torch.Tensor, bits: torch.Tensor, low: float, high: float) -> torch.Tensor:
    """Mid-rise uniform quantizer with per-prompt resolution; bits shape broadcastable to v."""
    levels = torch.pow(2.0, bits.float())
    step = (high - low) / levels
    idx = torch.floor((v.clamp(low, high) - low) / step)
    idx = torch.minimum(idx, levels - 1)
    return low + (idx + 0.5) * step


def sample_batch(pool: TaskPool, args, const: torch.Tensor, gen: torch.Generator, device):
    b, t, nt, nr, m = args.batch_size, args.train_pairs, args.nt, args.nr, args.modulation
    idx = torch.randint(pool.n, (b,), generator=gen, device=device)
    h, s2, qb = pool.h[idx], pool.sigma2[idx], pool.bits[idx]
    # Dir(1_M) = normalized i.i.d. Exp(1)
    e = -torch.log(torch.rand(b, t, nt, m, generator=gen, device=device).clamp_min(1e-12))
    prior = e / e.sum(-1, keepdim=True)
    u = torch.rand(b, t, nt, 1, generator=gen, device=device)
    sym = (u > prior.cumsum(-1)).sum(-1).clamp_max(m - 1)  # [b, t, nt]
    x = const[sym]  # [b, t, nt] complex
    nscale = torch.sqrt(s2 / 2.0)[:, None, None]
    noise = torch.complex(torch.randn(b, t, nr, generator=gen, device=device),
                          torch.randn(b, t, nr, generator=gen, device=device)) * nscale
    yc = torch.einsum("brn,btn->btr", h, x) + noise
    qbb = qb[:, None, None]
    yr = quantize(yc.real, qbb, args.clip_min, args.clip_max)
    yi = quantize(yc.imag, qbb, args.clip_min, args.clip_max)
    tokens = torch.zeros(b, 2 * t, 2 * nr + nt * m, device=device)
    tokens[:, 0::2, :nr] = yr
    tokens[:, 0::2, nr:2 * nr] = yi
    tokens[:, 0::2, 2 * nr:] = prior.reshape(b, t, nt * m)
    tokens[:, 1::2, :nt] = x.real
    tokens[:, 1::2, nt:2 * nt] = x.imag
    return tokens, sym


def lr_at(step: int, args) -> float:
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    prog = (step - args.warmup) / max(1, args.steps - args.warmup)
    return args.lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


def save_final(model: ICLEqualizer, out_dir: Path, args, extra: dict) -> None:
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out_dir / "weights.pt")
    meta = {"model": model.config(), "train_args": vars(args), "param_count": parameter_count(model), **extra}
    (out_dir / "config.json").write_text(json.dumps(meta, indent=2) + "\n")


def train(args) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "weights.pt").exists() and (out_dir / "config.json").exists():
        done = json.loads((out_dir / "config.json").read_text())
        if done.get("finished_steps") == args.steps:
            print(f"[train] {out_dir} already finished ({args.steps} steps)", flush=True)
            return
    if torch.cuda.is_available() and not args.cpu:
        n = torch.cuda.device_count()
        device = torch.device(f"cuda:{min(args.gpu, n - 1)}")
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        device = torch.device("cpu")
    torch.manual_seed(args.seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed)
    pool_gen = torch.Generator(device=device)
    pool_gen.manual_seed(args.seed + 100_003)
    pool = TaskPool(args, device, pool_gen)
    const, _ = constellation(args.modulation)
    const = const.to(device)
    model = ICLEqualizer(args.nt, args.nr, args.modulation, args.dim, args.layers, args.heads, args.ff,
                         max_len=max(args.max_len, 2 * args.train_pairs)).to(device)
    w = torch.log1p(args.lam * torch.arange(1, args.train_pairs + 1, device=device, dtype=torch.float32))
    w = w / w.sum()
    use_graph = device.type == "cuda" and not args.no_graph
    opt = None
    lr_t = None
    if use_graph:
        try:
            lr_t = torch.tensor(lr_at(0, args), device=device)
            opt = torch.optim.AdamW(model.parameters(), lr=lr_t, betas=(0.9, 0.999),
                                    weight_decay=args.weight_decay, capturable=True, fused=True)
        except Exception as exc:
            print(f"[train] capturable optimizer unavailable ({exc!r}); using eager steps", flush=True)
            use_graph, lr_t, opt = False, None, None
    if opt is None:
        kw = {"fused": True} if device.type == "cuda" else {}
        opt = torch.optim.AdamW(model.parameters(), lr=lr_at(0, args), betas=(0.9, 0.999),
                                weight_decay=args.weight_decay, **kw)

    state_path = out_dir / "train_state.pt"
    start = 0
    if state_path.exists():
        st = torch.load(state_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        gen.set_state(st["gen"].cpu())
        start = int(st["step"])
        print(f"[train] resumed from step {start}", flush=True)
    if lr_t is not None:  # the captured graph must read this exact tensor
        lr_t.fill_(lr_at(start, args))
        for g in opt.param_groups:
            g["lr"] = lr_t

    tokens0, labels0 = sample_batch(pool, args, const, gen, device)
    static_tokens = tokens0.clone()
    static_labels = labels0.clone()

    def loss_fn() -> torch.Tensor:
        logits = model(static_tokens)[:, 0::2]  # query positions -> [b, T, nt, M]
        ce = F.cross_entropy(logits.reshape(-1, args.modulation), static_labels.reshape(-1), reduction="none")
        ce = ce.view(args.batch_size, args.train_pairs, args.nt).sum(-1)
        return (ce * w).sum(-1).mean()

    def step_eager() -> torch.Tensor:
        opt.zero_grad(set_to_none=True)
        loss = loss_fn()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        return loss

    graph = None
    static_loss = None
    if use_graph:
        try:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):  # warm-up iterations required before capture (they are real updates)
                    step_eager()
            torch.cuda.current_stream().wait_stream(s)
            graph = torch.cuda.CUDAGraph()
            opt.zero_grad(set_to_none=True)
            with torch.cuda.graph(graph):
                static_loss = loss_fn()
                static_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                opt.step()
            print("[train] CUDA graph captured", flush=True)
        except Exception as exc:  # fall back to eager execution
            print(f"[train] CUDA graph capture failed ({exc!r}); using eager steps", flush=True)
            graph = None
            if isinstance(lr_t, torch.Tensor):
                for g in opt.param_groups:
                    g["lr"] = float(lr_t)
                    g["capturable"] = False

    t0 = time.time()
    run_loss = 0.0
    for step in range(start, args.steps):
        tokens, labels = sample_batch(pool, args, const, gen, device)
        static_tokens.copy_(tokens)
        static_labels.copy_(labels)
        lr = lr_at(step, args)
        if graph is not None:
            lr_t.fill_(lr)
            graph.replay()
            loss = static_loss
        else:
            for g in opt.param_groups:
                g["lr"] = lr
            loss = step_eager()
        if (step + 1) % args.log_every == 0:
            run_loss = float(loss.detach())
            el = time.time() - t0
            print(json.dumps({"step": step + 1, "loss": round(run_loss, 5), "lr": lr,
                              "ms_per_step": round(1000 * el / (step + 1 - start), 3)}), flush=True)
        if (step + 1) % args.save_every == 0 or step + 1 == args.steps:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "gen": gen.get_state(),
                        "step": step + 1}, state_path)
            if (step + 1) in args.snapshots:
                snap = out_dir / f"snap_{step + 1}"
                snap.mkdir(exist_ok=True)
                save_final(model, snap, args, {"finished_steps": step + 1})
    save_final(model, out_dir, args, {"finished_steps": args.steps, "final_loss": run_loss})
    print(f"[train] done: {out_dir} params={parameter_count(model)} time={time.time() - t0:.0f}s", flush=True)


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", required=True)
    p.add_argument("--nt", type=int, default=4)
    p.add_argument("--nr", type=int, default=4)
    p.add_argument("--modulation", type=int, default=4)
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--ff", type=int, default=1024)
    p.add_argument("--max-len", type=int, default=80)
    p.add_argument("--train-pairs", type=int, default=40)
    p.add_argument("--task-pool", type=int, default=2 ** 15)
    p.add_argument("--sigma2-min", type=float, default=1e-3)
    p.add_argument("--sigma2-max", type=float, default=1.0)
    p.add_argument("--bits-min", type=int, default=2)
    p.add_argument("--bits-max", type=int, default=10)
    p.add_argument("--clip-min", type=float, default=-4.0)
    p.add_argument("--clip-max", type=float, default=4.0)
    p.add_argument("--steps", type=int, default=400_000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=4000)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--lam", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--no-graph", action="store_true")
    p.add_argument("--log-every", type=int, default=5000)
    p.add_argument("--save-every", type=int, default=20000)
    p.add_argument("--snapshots", type=int, nargs="*", default=[100_000, 200_000])
    return p.parse_args(argv)


if __name__ == "__main__":
    train(parse())
