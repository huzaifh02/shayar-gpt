"""
Publish Shayar-GPT to Hugging Face: a model repo with the weights, and a Space running the demo.

    huggingface-cli login          # or: python -c "from huggingface_hub import login; login()"
    python publish_hf.py --ckpt out-full/ckpt.pt

Creates (under your username):
    https://huggingface.co/<you>/shayar-gpt          model weights + model card
    https://huggingface.co/spaces/<you>/shayar-gpt   live Gradio demo
"""

import argparse
import os
import tempfile

import torch
from huggingface_hub import HfApi

try:
    import gradio
    GRADIO_VERSION = gradio.__version__
except ImportError:
    GRADIO_VERSION = "6.33.0"

HERE = os.path.dirname(os.path.abspath(__file__))
GITHUB_URL = "https://github.com/huzaifh02/shayar-gpt"

SPACE_README = """---
title: Shayar-GPT
emoji: 🪶
colorFrom: red
colorTo: yellow
sdk: gradio
sdk_version: {gradio_version}
app_file: app.py
pinned: false
license: mit
short_description: A GPT trained from scratch that writes Urdu poetry
---

# Shayar-GPT · شاعر جی پی ٹی

A {params:.1f}M-parameter GPT built and trained from scratch on {couplets:,} Urdu couplets.
Pick a poet and it writes in that style, one character at a time.

Code: {github} · Weights: https://huggingface.co/{model_repo}
"""

MODEL_CARD = """---
language: ur
license: mit
tags: [urdu, poetry, gpt, from-scratch, character-level, ghazal]
---

# Shayar-GPT

A character-level GPT trained **from scratch** on {couplets:,} Urdu couplets from {n_poets} poets
(Ghalib, Iqbal, Faiz, Meer, Jaun Elia and more), following Karpathy's *Let's build GPT*.

- Parameters: {params:.2f}M ({n_layer} layers, {n_head} heads, {n_embd} channels, context {block_size})
- Vocabulary: {vocab_size} characters
- Validation loss: {val_loss:.4f} (cross-entropy per character)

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
    model_repo, space_repo = f"{user}/{args.name}", f"{user}/{args.name}"

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    slim = {k: ckpt[k] for k in ("model", "config", "meta", "iter", "val_loss")}
    cfg, meta = ckpt["config"], ckpt["meta"]
    params = sum(v.numel() for k, v in ckpt["model"].items() if not k.endswith("tril")) / 1e6
    couplets = sum(p["couplets"] for p in meta["poets"])

    with tempfile.TemporaryDirectory() as tmp:
        weights = os.path.join(tmp, "shayar-gpt.pt")
        torch.save(slim, weights)

        api.create_repo(model_repo, exist_ok=True)
        api.upload_file(path_or_fileobj=weights, path_in_repo="shayar-gpt.pt", repo_id=model_repo)
        card = MODEL_CARD.format(couplets=couplets, n_poets=len(meta["poets"]), params=params,
                                 val_loss=ckpt["val_loss"], github=GITHUB_URL, space_repo=space_repo,
                                 vocab_size=cfg["vocab_size"], n_layer=cfg["n_layer"], n_head=cfg["n_head"],
                                 n_embd=cfg["n_embd"], block_size=cfg["block_size"])
        api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=model_repo)
        loss_png = os.path.join(os.path.dirname(args.ckpt), "loss.png")
        if os.path.exists(loss_png):
            api.upload_file(path_or_fileobj=loss_png, path_in_repo="loss.png", repo_id=model_repo)
        print(f"model: https://huggingface.co/{model_repo}")

        api.create_repo(space_repo, repo_type="space", space_sdk="gradio", exist_ok=True)
        readme = SPACE_README.format(gradio_version=GRADIO_VERSION, params=params, couplets=couplets,
                                     github=GITHUB_URL, model_repo=model_repo)
        requirements = "torch\nnumpy\nhuggingface_hub\n"
        uploads = {"README.md": readme.encode(), "requirements.txt": requirements.encode()}
        for f in ("app.py", "model.py", "sample.py"):
            uploads[f] = os.path.join(HERE, f)
        for path_in_repo, content in uploads.items():
            api.upload_file(path_or_fileobj=content, path_in_repo=path_in_repo, repo_id=space_repo, repo_type="space")
        api.add_space_variable(space_repo, "SHAYAR_MODEL_REPO", model_repo)
        print(f"demo:  https://huggingface.co/spaces/{space_repo}  (takes a few minutes to build)")


if __name__ == "__main__":
    main()
