"""
Write a small inference-only checkpoint (no optimizer state) for the demo and Hugging Face.

    python export.py out-full/ckpt.pt shayar-gpt.pt
"""

import sys

import torch


def main():
    src, dst = sys.argv[1], sys.argv[2]
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    slim = {k: ckpt[k] for k in ("model", "config", "meta", "iter", "val_loss")}
    torch.save(slim, dst)
    n = sum(v.numel() for k, v in ckpt["model"].items() if not k.endswith("tril"))
    print(f"wrote {dst}: {n / 1e6:.2f}M parameters, val loss {ckpt['val_loss']:.4f} at iter {ckpt['iter']}")


if __name__ == "__main__":
    main()
