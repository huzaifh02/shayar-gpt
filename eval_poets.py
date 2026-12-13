"""
Does the poet tag actually change the model's predictions?

For held-out (validation) blocks, compare the loss on the poem text when it is tagged with the
correct poet versus a randomly chosen wrong one. If conditioning works, the correct tag should
give a lower loss for most blocks. Only verse characters are scored, never the tag lines.
Works for both data formats (one <poet> tag per block, or <poet|lang> before every couplet).

    python eval_poets.py --ckpt out-full/ckpt.pt
"""

import argparse
import os
import random
import re

import numpy as np
import torch

from sample import default_device, load_model

BIG_POET = 1000   # couplets; poets above this are reported separately from the smaller ones


def poem_loss(model, stoi, block, device):
    text = "\n\n" + block
    ids = torch.tensor([[stoi[c] for c in text]], device=device)[:, :model.config.block_size + 1]
    logits, _ = model(ids[:, :-1])
    logprobs = torch.log_softmax(logits[0].float(), dim=-1)
    targets = ids[0, 1:]
    nll = -logprobs[torch.arange(len(targets)), targets]
    # score a character only if it sits on a verse line (not a tag line, not a line break)
    verse = np.zeros(len(text), dtype=bool)
    start = 0
    for line in text.split("\n"):
        if line and not line.startswith("<"):
            verse[start:start + len(line)] = True
        start += len(line) + 1
    mask = torch.tensor(verse[1:len(targets) + 1], device=device)
    return nll[mask].mean().item()


def retag(block, tag, other):
    return re.sub(rf"<{re.escape(tag)}(?=[|>])", f"<{other}", block)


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
    demo = {p["tag"]: p["couplets"] for p in meta["poets"] if p["in_demo"]}
    demo_tags = list(demo)

    text = "".join(itos[i] for i in np.fromfile(os.path.join(args.data_dir, "val.bin"), dtype=np.uint16))
    tag_of = lambda b: b[1:b.index(">")].split("|")[0]
    blocks = [b for b in text.split("\n\n") if b.startswith("<") and ">" in b and tag_of(b) in demo]
    rng = random.Random(0)
    blocks = rng.sample(blocks, min(args.blocks, len(blocks)))

    rows = []
    for b in blocks:
        tag = tag_of(b)
        other = rng.choice([t for t in demo_tags if t != tag])
        rows.append((demo[tag], poem_loss(model, stoi, b, device), poem_loss(model, stoi, retag(b, tag, other), device)))

    sizes, right, wrong = (np.array(c) for c in zip(*rows))
    print(f"validation blocks: {len(right)}")
    print(f"loss with the correct poet tag: {right.mean():.4f}")
    print(f"loss with a wrong poet tag:     {wrong.mean():.4f}")
    print(f"correct tag gives lower loss in {np.mean(right < wrong) * 100:.0f}% of blocks")
    for name, sel in ((f"poets with >= {BIG_POET} couplets", sizes >= BIG_POET),
                      (f"poets with <  {BIG_POET} couplets", sizes < BIG_POET)):
        if sel.any():
            print(f"  {name}: {np.mean(right[sel] < wrong[sel]) * 100:.0f}% of {sel.sum()} blocks")


if __name__ == "__main__":
    main()
