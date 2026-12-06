"""
Publish Shayar-GPT to Hugging Face: a model repo with the weights, and a free static Space
that runs the model in the visitor's browser with ONNX Runtime Web.

    python -c "from huggingface_hub import login; login()"     # or set HF_TOKEN
    python publish_hf.py --ckpt out-full/ckpt.pt

Creates or updates (under your username):
    https://huggingface.co/<you>/shayar-gpt          PyTorch + ONNX weights, model card
    https://huggingface.co/spaces/<you>/shayar-gpt   live demo (static, no server needed)
"""

import argparse
import os
import tempfile

import torch
from huggingface_hub import HfApi

from export_web import export

HERE = os.path.dirname(os.path.abspath(__file__))
GITHUB_URL = "https://github.com/huzaifh02/shayar-gpt"

SPACE_README = """---
title: Shayar-GPT
emoji: 🪶
colorFrom: red
colorTo: yellow
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: A GPT trained from scratch that writes Urdu poetry
---

# Shayar-GPT · شاعر جی پی ٹی

A {params:.1f}M-parameter GPT built and trained from scratch on {couplets:,} Urdu couplets.
Pick a poet and it writes in that style, one character at a time, entirely in your browser.

Code: {github} · Weights: https://huggingface.co/{model_repo}
"""

MODEL_CARD = """---
language: ur
license: mit
tags: [urdu, poetry, gpt, from-scratch, character-level, ghazal, onnx]
---

# Shayar-GPT

A character-level GPT trained **from scratch** on {couplets:,} Urdu couplets from {n_poets} poets
(Ghalib, Iqbal, Faiz, Meer, Jaun Elia and more), following Karpathy's *Let's build GPT*.

- Parameters: {params:.2f}M ({n_layer} layers, {n_head} heads, {n_embd} channels, context {block_size})
- Vocabulary: {vocab_size} characters
- Validation loss: {val_loss:.4f} (cross-entropy per character)

Files:
- `shayar-gpt.pt`: PyTorch weights, config and vocabulary (load with `sample.load_model` from the GitHub repo)
- `model.onnx` + `meta.json`: the same model for ONNX Runtime; returns next-character logits and attention for the last position

Start the text with a poet tag such as `<غالب>` followed by a newline and the model continues in that poet's style.
Code, data pipeline and training notebook: {github}

Demo: https://huggingface.co/spaces/{space_repo}

Poetry data collected by the Rekhta Foundation (https://www.rekhta.org). Educational, non-commercial project.
"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="out-full/ckpt.pt")
    p.add_argument("--name", default="shayar-gpt", help="name for both the model repo and the Space")
    args = p.parse_args()

    api = HfApi()
    user = api.whoami()["name"]
    model_repo = space_repo = f"{user}/{args.name}"

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    slim = {k: ckpt[k] for k in ("model", "config", "meta", "iter", "val_loss")}
    cfg, meta = ckpt["config"], ckpt["meta"]
    params = sum(v.numel() for k, v in ckpt["model"].items() if not k.endswith("tril")) / 1e6
    couplets = sum(p["couplets"] for p in meta["poets"])

    with tempfile.TemporaryDirectory() as tmp:
        weights = os.path.join(tmp, "shayar-gpt.pt")
        torch.save(slim, weights)
        export(args.ckpt, tmp)
        onnx_path, meta_path = os.path.join(tmp, "model.onnx"), os.path.join(tmp, "meta.json")

        api.create_repo(model_repo, exist_ok=True)
        card = MODEL_CARD.format(couplets=couplets, n_poets=len(meta["poets"]), params=params,
                                 val_loss=ckpt["val_loss"], github=GITHUB_URL, space_repo=space_repo,
                                 vocab_size=cfg["vocab_size"], n_layer=cfg["n_layer"], n_head=cfg["n_head"],
                                 n_embd=cfg["n_embd"], block_size=cfg["block_size"])
        model_files = {"shayar-gpt.pt": weights, "model.onnx": onnx_path, "meta.json": meta_path,
                       "README.md": card.encode()}
        loss_png = os.path.join(os.path.dirname(args.ckpt), "loss.png")
        if os.path.exists(loss_png):
            model_files["loss.png"] = loss_png
        for path_in_repo, content in model_files.items():
            api.upload_file(path_or_fileobj=content, path_in_repo=path_in_repo, repo_id=model_repo)
        print(f"model: https://huggingface.co/{model_repo}")

        api.create_repo(space_repo, repo_type="space", space_sdk="static", exist_ok=True)
        readme = SPACE_README.format(params=params, couplets=couplets, github=GITHUB_URL, model_repo=model_repo)
        space_files = {"README.md": readme.encode(), "model.onnx": onnx_path, "meta.json": meta_path}
        for f in ("index.html", "app.js", "shayar.js"):
            space_files[f] = os.path.join(HERE, "web", f)
        for path_in_repo, content in space_files.items():
            api.upload_file(path_or_fileobj=content, path_in_repo=path_in_repo, repo_id=space_repo, repo_type="space")
        print(f"demo:  https://huggingface.co/spaces/{space_repo}")


if __name__ == "__main__":
    main()
