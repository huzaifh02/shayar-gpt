"""
Train Shayar-GPT.

    python train.py --preset tiny          # ~2 minutes on a laptop, just to check everything works
    python train.py --preset mac           # ~3.2M params, under an hour on an Apple M1
    python train.py --preset full          # Karpathy's final settings (~10.8M params), meant for a GPU
    python train.py --preset full --resume # continue from out-full/last.pt

Any setting can be overridden, e.g. --max_iters 8000 --out_dir /content/drive/MyDrive/shayar
"""

import argparse
import contextlib
import csv
import math
import os
import pickle
import time

import numpy as np
import torch

from model import GPT, GPTConfig

PRESETS = {
    "tiny": dict(n_layer=4, n_head=4, n_embd=128, block_size=128, dropout=0.1,
                 batch_size=32, max_iters=600, eval_interval=100, eval_iters=20,
                 learning_rate=1e-3, warmup_iters=50),
    "mac": dict(n_layer=4, n_head=4, n_embd=256, block_size=128, dropout=0.1,
                batch_size=32, max_iters=3000, eval_interval=250, eval_iters=50,
                learning_rate=1e-3, warmup_iters=100),
    "full": dict(n_layer=6, n_head=6, n_embd=384, block_size=256, dropout=0.2,
                 batch_size=64, max_iters=5000, eval_interval=250, eval_iters=200,
                 learning_rate=3e-4, warmup_iters=100),
}
SAMPLE_POET = "غالب"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=PRESETS, default="tiny")
    p.add_argument("--data_dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
    p.add_argument("--out_dir", default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", default=None, help="cuda, mps or cpu (default: best available)")
    p.add_argument("--seed", type=int, default=1337)
    for key, value in PRESETS["full"].items():
        p.add_argument(f"--{key}", type=type(value), default=None)
    args = p.parse_args()
    for key, value in PRESETS[args.preset].items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    args.out_dir = args.out_dir or f"out-{args.preset}"
    args.device = args.device or ("cuda" if torch.cuda.is_available() else
                                  "mps" if torch.backends.mps.is_available() else "cpu")
    return args


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = args.device

    with open(os.path.join(args.data_dir, "meta.pkl"), "rb") as f:
        meta = pickle.load(f)
    train_data = np.memmap(os.path.join(args.data_dir, "train.bin"), dtype=np.uint16, mode="r")
    val_data = np.memmap(os.path.join(args.data_dir, "val.bin"), dtype=np.uint16, mode="r")

    def get_batch(split):
        data = train_data if split == "train" else val_data
        ix = torch.randint(len(data) - args.block_size, (args.batch_size,))
        x = torch.stack([torch.from_numpy(data[i:i + args.block_size].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + args.block_size].astype(np.int64)) for i in ix])
        return x.to(device), y.to(device)

    config = GPTConfig(vocab_size=meta["vocab_size"], block_size=args.block_size, n_embd=args.n_embd,
                       n_head=args.n_head, n_layer=args.n_layer, dropout=args.dropout)
    model = GPT(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    # float16 autocast roughly doubles speed on Colab's T4 GPU
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    autocast = (lambda: torch.autocast("cuda", dtype=torch.float16)) if use_amp else contextlib.nullcontext

    start_iter, best_val = 0, float("inf")
    last_path = os.path.join(args.out_dir, "last.pt")
    if args.resume and os.path.exists(last_path):
        ckpt = torch.load(last_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_iter, best_val = ckpt["iter"] + 1, ckpt["best_val"]
        print(f"resumed from {last_path} at iter {start_iter}, best val {best_val:.4f}")

    print(f"device {device} | {model.num_params() / 1e6:.2f}M parameters | "
          f"train {len(train_data):,} tokens, val {len(val_data):,} tokens")
    print(f"config: {config}")

    def lr_at(it):
        # linear warmup, then cosine decay to 10% of the peak learning rate
        if it < args.warmup_iters:
            return args.learning_rate * (it + 1) / args.warmup_iters
        progress = (it - args.warmup_iters) / max(1, args.max_iters - args.warmup_iters)
        return args.learning_rate * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress))))

    @torch.no_grad()
    def estimate_loss():
        model.eval()
        out = {}
        for split in ("train", "val"):
            losses = torch.zeros(args.eval_iters)
            for k in range(args.eval_iters):
                X, Y = get_batch(split)
                with autocast():
                    _, loss = model(X, Y)
                losses[k] = loss.item()
            out[split] = losses.mean().item()
        model.train()
        return out

    def sample_text(n=200):
        model.eval()
        stoi, itos = meta["stoi"], meta["itos"]
        start = torch.tensor([[stoi[c] for c in f"<{SAMPLE_POET}>\n"]], device=device)
        out = model.generate(start, n, temperature=0.8, top_k=20, stop_token=stoi["\n"])
        model.train()
        return "".join(itos[i] for i in out[0].tolist())

    def save(path, it, losses):
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "config": config.__dict__, "iter": it, "best_val": best_val,
                    "val_loss": losses["val"], "meta": meta}, path)

    log_path = os.path.join(args.out_dir, "log.csv")
    if not (args.resume and os.path.exists(log_path)):
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["iter", "train_loss", "val_loss", "lr", "seconds"])

    t0 = time.time()
    for it in range(start_iter, args.max_iters):
        lr = lr_at(it)
        for group in optimizer.param_groups:
            group["lr"] = lr

        if it % args.eval_interval == 0 or it == args.max_iters - 1:
            losses = estimate_loss()
            elapsed = time.time() - t0
            print(f"step {it:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} | lr {lr:.2e} | {elapsed:6.0f}s")
            with open(log_path, "a", newline="") as f:
                csv.writer(f).writerow([it, f"{losses['train']:.4f}", f"{losses['val']:.4f}", f"{lr:.2e}", f"{elapsed:.0f}"])
            if losses["val"] < best_val:
                best_val = losses["val"]
                save(os.path.join(args.out_dir, "ckpt.pt"), it, losses)
            save(last_path, it, losses)
            if it > 0:
                print(sample_text().rstrip() + "\n")

        X, Y = get_batch("train")
        with autocast():
            _, loss = model(X, Y)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

    print(f"done in {time.time() - t0:.0f}s | best val loss {best_val:.4f} | checkpoint: {os.path.join(args.out_dir, 'ckpt.pt')}")
    plot_losses(log_path, os.path.join(args.out_dir, "loss.png"))


def plot_losses(log_path, png_path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    rows = list(csv.DictReader(open(log_path)))
    its = [int(r["iter"]) for r in rows]
    plt.figure(figsize=(7, 4))
    plt.plot(its, [float(r["train_loss"]) for r in rows], label="train")
    plt.plot(its, [float(r["val_loss"]) for r in rows], label="val")
    plt.xlabel("iteration")
    plt.ylabel("cross-entropy loss")
    plt.title("Shayar-GPT training")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(png_path, dpi=150)
    print(f"saved {png_path}")


if __name__ == "__main__":
    main()
