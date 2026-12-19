"""
Generate Urdu poetry from a trained Shayar-GPT checkpoint.

    python sample.py --poet Ghalib
    python sample.py --poet Iqbal --prompt "خودی کو کر بلند اتنا" --couplets 3
    python sample.py --list_poets
"""

import argparse
import os

import torch

from model import GPT, GPTConfig


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(ckpt_path, device="cpu"):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = GPT(GPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, ckpt["meta"]


def find_poet(meta, query):
    """Match a poet by id, English name (or part of it), or Urdu tag."""
    q = query.strip().lower()
    for p in meta["poets"]:
        if q in (p["id"], p["tag"], p["name"].lower()):
            return p
    for p in meta["poets"]:
        if q in p["name"].lower():
            return p
    raise ValueError(f"unknown poet {query!r}; run with --list_poets")


def completes_word_loop(text):
    """True if ending the current word now would repeat the same word three times in a row.

    Doubling a word is normal in Urdu (کیا کیا، دھیرے دھیرے); a third copy is a sampling loop.
    A usual repetition penalty would also punish common letters and the radif in a character model.
    """
    words = text.split("\n")[-1].split(" ")
    partial, done = words[-1], [w for w in words[:-1] if w]
    return bool(partial) and len(done) >= 2 and done[-1] == done[-2] == partial


MAQTA = "مقطع"
DEMO_POETS = ["ghalib", "iqbal", "meer"]   # the three poets with the most training data


def demo_poets(meta):
    """Poets offered in the demos. Training uses every poet; this only limits the menu."""
    by_id = {p["id"]: p for p in meta["poets"]}
    return [by_id[i] for i in DEMO_POETS if i in by_id]


def couplet_tag(meta, poet, lang="ur", maqta=False):
    """The tag line the model saw in training: <poet> (format 1) or <poet|lang> / <poet|lang|مقطع> (format 2)."""
    if meta.get("format", 1) < 2:
        return f"<{poet['tag']}>"
    return f"<{poet['tag']}|{lang}|{MAQTA}>" if maqta else f"<{poet['tag']}|{lang}>"


def model_text(meta, poet, lines, lang="ur"):
    """The exact text the model reads for a poem: tag line(s) and misre, as in the training data."""
    if meta.get("format", 1) < 2:
        return f"\n\n{couplet_tag(meta, poet)}\n" + "\n".join(lines)
    n = (len(lines) + 1) // 2
    parts = []
    for i in range(n):
        parts.append(couplet_tag(meta, poet, lang, maqta=i == n - 1))
        parts += lines[2 * i:2 * i + 2]
    return "\n\n" + "\n".join(parts)


@torch.no_grad()
def write_poem(model, meta, poet, prompt="", couplets=2, temperature=0.8, top_k=20, device="cpu", lang="ur",
               use_cache=True):
    """Returns the generated misre (lines) as a list of strings, starting with the prompt if given.

    While lines are still missing, the model may not end the poem early (a blank line) or start a
    tag on its own, so it always writes the requested number of couplets. In format 2 the tag line
    before each couplet is inserted here, with the maqta mark on the last couplet.

    use_cache=True runs only the new characters through the model each step (KV cache); False reruns
    the whole window. Both give the same poem for the same seed while the text fits in block_size.
    """
    cache = {}
    stoi, itos = meta["stoi"], meta["itos"]
    two = meta.get("format", 1) >= 2
    prompt = "".join(c for c in prompt.strip() if c in stoi and c not in "<>\n")
    # in the training text every block starts after a blank line, so the prompt starts the same way
    header = f"\n\n{couplet_tag(meta, poet, lang, maqta=couplets == 1)}\n"
    idx = torch.tensor([[stoi[c] for c in header + prompt]], dtype=torch.long, device=device)
    newline, space = stoi["\n"], stoi[" "]
    tag_chars = [stoi[c] for c in "<>"]
    n_lines = 2 * couplets
    lines_done = 0
    text = prompt
    forced = []
    for _ in range(n_lines * 90):
        if forced:
            idx = torch.cat((idx, torch.tensor([[stoi[forced.pop(0)]]], device=device)), dim=1)
            continue
        if use_cache:
            logits = model.next_logits_cached(idx, cache)[0] / max(temperature, 1e-5)
        else:
            logits, _ = model(idx[:, -model.config.block_size:])
            logits = logits[0, -1, :] / max(temperature, 1e-5)
        logits[tag_chars] = -float("inf")
        if idx[0, -1].item() == newline:
            logits[newline] = -float("inf")
        if completes_word_loop(text):
            logits[[space, newline]] = -float("inf")
        if top_k is not None:
            kth = torch.topk(logits, min(top_k, logits.size(-1))).values[-1]
            logits[logits < kth] = -float("inf")
        next_id = torch.multinomial(torch.softmax(logits, dim=-1), 1)
        idx = torch.cat((idx, next_id.view(1, 1)), dim=1)
        text += itos[next_id.item()]
        if next_id.item() == newline:
            lines_done += 1
            if lines_done == n_lines:
                break
            if two and lines_done % 2 == 0:
                last = lines_done // 2 == couplets - 1
                forced = list(couplet_tag(meta, poet, lang, maqta=last) + "\n")
    return [line.strip() for line in text.split("\n") if line.strip()][:n_lines]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=None, help="default: out-full/ckpt.pt, else out-tiny/ckpt.pt")
    p.add_argument("--poet", default="Ghalib")
    p.add_argument("--prompt", default="", help="optional first misra (or its beginning) in Urdu")
    p.add_argument("--couplets", type=int, default=2)
    p.add_argument("--lang", choices=("ur", "fa"), default="ur", help="Persian (fa) only exists for Iqbal")
    p.add_argument("--num_samples", type=int, default=3)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=20)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--list_poets", action="store_true")
    args = p.parse_args()

    ckpt = args.ckpt or next((c for c in ("out-full/ckpt.pt", "out-tiny/ckpt.pt") if os.path.exists(c)), None)
    if ckpt is None:
        raise SystemExit("no checkpoint found; train first with: python train.py")
    device = args.device or default_device()
    model, meta = load_model(ckpt, device)

    if args.list_poets:
        for poet in meta["poets"]:
            print(f"{poet['name']:22} {poet['tag']:>15}  {poet['couplets']:6} couplets")
        return

    if args.seed is not None:
        torch.manual_seed(args.seed)
    poet = find_poet(meta, args.poet)
    print(f"{poet['name']} ({poet['tag']}) | checkpoint {ckpt}\n")
    for _ in range(args.num_samples):
        for line in write_poem(model, meta, poet, args.prompt, args.couplets, args.temperature, args.top_k, device,
                               lang=args.lang):
            print(line)
        print("-" * 40)


if __name__ == "__main__":
    main()
