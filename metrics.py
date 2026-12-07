"""
Automated quality metrics for a checkpoint, next to the same metrics on real poetry.

    python metrics.py --ckpt out-gdrive-v2/ckpt.pt
    python metrics.py --ckpt out-gdrive/ckpt.pt --data_dir /path/to/old/data

Generates --n poems (cycling through the demo poets, fixed seed) and measures:
  radif consistency   share of second misras ending in the poem's most common final word
  takhallus           how often a signature (a word marked with ؔ) appears, whether it is only in the
                      last couplet, and whether it names the conditioned poet
  copying             share of word 6-grams / 8-grams and of whole lines that also occur in training
  language            share of poems that are Persian rather than Urdu
The "real" column applies the same measures to validation blocks (real poetry, never trained on).
"""

import argparse
import os
import re
from collections import Counter, defaultdict

import numpy as np
import torch

from sample import completes_word_loop, default_device, load_model

HERE = os.path.dirname(os.path.abspath(__file__))
TAKHALLUS_MARK = "ؔ"
URDU_LETTERS = set("ٹڈڑںےۓ")
URDU_WORDS = {"ہے", "ہیں", "میں", "کی", "کا", "کے", "کو", "نے", "سے", "نہیں", "تھا", "تھی", "تھے", "ہوں", "یہ", "وہ"}
PERSIAN_WORDS = {"است", "را", "می", "از", "نیست", "ہست", "چون", "چو", "ز", "بر", "ما", "تو را", "شد", "کرد", "باشد"}


def load_blocks(data_dir, split, itos):
    text = "".join(itos[i] for i in np.fromfile(os.path.join(data_dir, f"{split}.bin"), dtype=np.uint16))
    blocks = []
    for b in text.split("\n\n"):
        lines = b.strip("\n").split("\n")
        if lines and lines[0].startswith("<") and lines[0].endswith(">") and len(lines) >= 3:
            blocks.append((lines[0][1:-1], [l.strip() for l in lines[1:] if l.strip()]))
    return blocks


@torch.no_grad()
def generate(model, meta, tags, n_lines, temperature, top_k, device, block_loops=True):
    """Generate one poem per tag; all tags in a call must have the same length (same header length)."""
    stoi, itos = meta["stoi"], meta["itos"]
    headers = [f"\n\n<{t}>\n" for t in tags]
    idx = torch.tensor([[stoi[c] for c in h] for h in headers], dtype=torch.long, device=device)
    newline, space, banned = stoi["\n"], stoi[" "], [stoi["<"], stoi[">"]]
    texts = [""] * len(tags)
    lines_done = torch.zeros(len(tags), dtype=torch.long, device=device)
    for _ in range(n_lines * 70):
        logits, _ = model(idx[:, -model.config.block_size:])
        logits = logits[:, -1, :] / temperature
        logits[:, banned] = -float("inf")
        logits[idx[:, -1] == newline, newline] = -float("inf")
        if block_loops:
            for row, text in enumerate(texts):
                if completes_word_loop(text):
                    logits[row, [space, newline]] = -float("inf")
        kth = torch.topk(logits, top_k, dim=-1).values[:, -1:]
        logits[logits < kth] = -float("inf")
        nxt = torch.multinomial(torch.softmax(logits, dim=-1), 1)
        idx = torch.cat((idx, nxt), dim=1)
        texts = [t + itos[i] for t, i in zip(texts, nxt[:, 0].tolist())]
        lines_done += (nxt[:, 0] == newline).long()
        if bool((lines_done >= n_lines).all()):
            break
    poems = []
    for row, h in zip(idx.tolist(), headers):
        text = "".join(itos[i] for i in row)[len(h):]
        poems.append([l.strip() for l in text.split("\n") if l.strip()][:n_lines])
    return poems


def last_word(line):
    words = line.replace(TAKHALLUS_MARK, "").split()
    return words[-1] if words else ""


def radif_consistency(lines):
    ends = [last_word(l) for l in lines[1::2]]
    if len(ends) < 2:
        return None
    return Counter(ends).most_common(1)[0][1] / len(ends)


def takhallus_info(tag, lines):
    hits = [(i, w.replace(TAKHALLUS_MARK, "")) for i, l in enumerate(lines) for w in l.split() if TAKHALLUS_MARK in w]
    if not hits:
        return None
    last_couplet = {len(lines) - 2, len(lines) - 1}
    tag_words = set(tag.split())
    return {
        "only_last": all(i in last_couplet for i, _ in hits),
        "own_poet": any(w in tag_words or any(t.startswith(w) or w.startswith(t) for t in tag_words) for _, w in hits),
    }


def is_persian(lines):
    words = [w.replace(TAKHALLUS_MARK, "") for l in lines for w in l.split()]
    urdu = sum(c in URDU_LETTERS for l in lines for c in l) + sum(w in URDU_WORDS for w in words)
    persian = sum(w in PERSIAN_WORDS for w in words)
    return persian > urdu


def has_word_loop(lines):
    for line in lines:
        w = line.split()
        if any(w[i] == w[i + 1] == w[i + 2] for i in range(len(w) - 2)):
            return True
    return False


def ngrams(words, n):
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def summarize(poems, train_ngrams, train_lines):
    radif = [r for _, lines in poems if (r := radif_consistency(lines)) is not None]
    takh = [t for tag, lines in poems if (t := takhallus_info(tag, lines))]
    out = {
        "poems with a word 3x in a row": f"{np.mean([has_word_loop(lines) for _, lines in poems]) * 100:.0f}%",
        "radif consistency": f"{np.mean(radif) * 100:.0f}%",
        "poems with a takhallus": f"{len(takh) / len(poems) * 100:.0f}%",
        "  ...only in the last couplet": f"{np.mean([t['only_last'] for t in takh]) * 100:.0f}%" if takh else "-",
        "  ...naming the right poet": f"{np.mean([t['own_poet'] for t in takh]) * 100:.0f}%" if takh else "-",
    }
    for n in (6, 8):
        grams = [g for _, lines in poems for g in ngrams(" ".join(lines).replace(TAKHALLUS_MARK, "").split(), n)]
        out[f"word {n}-grams found in training"] = f"{np.mean([g in train_ngrams[n] for g in grams]) * 100:.1f}%"
    all_lines = [l for _, lines in poems for l in lines]
    out["whole lines found in training"] = f"{np.mean([l in train_lines for l in all_lines]) * 100:.1f}%"
    out["Persian poems"] = f"{np.mean([is_persian(lines) for _, lines in poems]) * 100:.0f}%"
    iqbal = [lines for tag, lines in poems if tag == "اقبال"]
    if iqbal:
        out["  ...of Iqbal's poems"] = f"{np.mean([is_persian(l) for l in iqbal]) * 100:.0f}%"
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="out-gdrive-v2/ckpt.pt")
    p.add_argument("--data_dir", default=os.path.join(HERE, "data"), help="the data this checkpoint was trained on")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--couplets", type=int, default=5)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=20)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--device", default=None)
    p.add_argument("--allow_loops", action="store_true", help="turn off the three-in-a-row word block")
    args = p.parse_args()

    device = args.device or default_device()
    model, meta = load_model(args.ckpt, device)
    itos = meta["itos"]
    n_lines = 2 * args.couplets

    train_blocks = load_blocks(args.data_dir, "train", itos)
    train_lines = {l for _, lines in train_blocks for l in lines}
    train_words = [w.replace(TAKHALLUS_MARK, "") for _, lines in train_blocks for l in lines for w in l.split()]
    train_ngrams = {n: ngrams(train_words, n) for n in (6, 8)}

    demo = [p["tag"] for p in meta["poets"] if p["in_demo"]]
    tags = [demo[i % len(demo)] for i in range(args.n)]
    by_length = defaultdict(list)
    for t in tags:
        by_length[len(t)].append(t)
    torch.manual_seed(args.seed)
    generated = []
    for group in by_length.values():
        generated += list(zip(group, generate(model, meta, group, n_lines, args.temperature, args.top_k, device,
                                              block_loops=not args.allow_loops)))

    real = [(tag, lines[:n_lines]) for tag, lines in load_blocks(args.data_dir, "val", itos)
            if tag in demo and len(lines) >= 4]

    gen_stats = summarize(generated, train_ngrams, train_lines)
    real_stats = summarize(real, train_ngrams, train_lines)
    print(f"{args.ckpt}: {len(generated)} generated poems of up to {args.couplets} couplets "
          f"vs {len(real)} real validation blocks\n")
    print(f"{'metric':36} {'generated':>10} {'real':>8}")
    for k in gen_stats:
        print(f"{k:36} {gen_stats[k]:>10} {real_stats.get(k, '-'):>8}")


if __name__ == "__main__":
    main()
