"""
Does the poet tag actually change the model's predictions?

For held-out (validation) blocks, compare the loss on the poem text when it is preceded by the
correct poet tag versus a randomly chosen wrong one. If conditioning works, the correct tag
should give a lower loss for most blocks.

    python eval_poets.py --ckpt out-full/ckpt.pt
"""

import argparse
import os
import random

import numpy as np
import torch

from sample import default_device, load_model


def poem_loss(model, stoi, tag, body, device):
    header = f"\n\n<{tag}>\n"
    ids = torch.tensor([[stoi[c] for c in header + body]], device=device)[:, :model.config.block_size + 1]
    logits, _ = model(ids[:, :-1])
    logprobs = torch.log_softmax(logits[0].float(), dim=-1)
    targets = ids[0, 1:]
    nll = -logprobs[torch.arange(len(targets)), targets]
    return nll[len(header) - 1:].mean().item()


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="out-full/ckpt.pt")
    p.add_argument("--data_dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
    p.add_argument("--blocks", type=int, default=500)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    device = args.device or default_device()
    model, meta = load_model(args.ckpt, device)
    stoi, itos = meta["stoi"], meta["itos"]
    demo_tags = [p["tag"] for p in meta["poets"] if p["in_demo"]]

    text = "".join(itos[i] for i in np.fromfile(os.path.join(args.data_dir, "val.bin"), dtype=np.uint16))
    blocks = [b for b in text.split("\n\n") if b.startswith("<") and b[1:b.index(">")] in demo_tags]
    rng = random.Random(0)
    blocks = rng.sample(blocks, min(args.blocks, len(blocks)))

    right, wrong = [], []
    for b in blocks:
        tag, body = b[1:b.index(">")], b[b.index(">") + 2:]
        other = rng.choice([t for t in demo_tags if t != tag])
        right.append(poem_loss(model, stoi, tag, body, device))
        wrong.append(poem_loss(model, stoi, other, body, device))

    right, wrong = np.array(right), np.array(wrong)
    print(f"validation blocks: {len(right)}")
    print(f"loss with the correct poet tag: {right.mean():.4f}")
    print(f"loss with a wrong poet tag:     {wrong.mean():.4f}")
    print(f"correct tag gives lower loss in {np.mean(right < wrong) * 100:.0f}% of blocks")


if __name__ == "__main__":
    main()
