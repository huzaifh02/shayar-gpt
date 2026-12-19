"""
Export a checkpoint for the in-browser demo in web/ (ONNX Runtime Web).

    python export_web.py --ckpt out-full/ckpt.pt

Writes web/model.onnx and web/meta.json. One graph serves both full-window runs and KV-cached steps:
  inputs   idx        int64   (1, T)                                    the new token ids
           past       float32 (n_layer, 2, n_head, P, head_size)        cached keys/values, P may be 0
  outputs  logits     float32 (1, T, vocab_size)
           present    float32 (n_layer, 2, n_head, P + T, head_size)    cache for the next call
           attention  float32 (n_layer, n_head, P + T)                  attention of the last new token
With P = 0 it is the plain model (prefill, and the attention viewer); with P > 0 it runs only the new tokens.

Before writing meta.json it checks, and fails loudly otherwise:
  a) PyTorch cached step logits == full-window logits (positions 1, 50, 300, 511)
  b) cached and uncached generation give identical poems for fixed seeds
  c) ONNX cached path == PyTorch cached path
"""

import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn

from sample import demo_poets, load_model, write_poem

HERE = os.path.dirname(os.path.abspath(__file__))
TOL = 1e-4


class CachedStep(nn.Module):
    """GPT.forward with the cache packed into one tensor, plus the attention of the last new token."""

    def __init__(self, gpt):
        super().__init__()
        self.gpt = gpt

    def forward(self, idx, past):
        gpt = self.gpt
        cfg = gpt.config
        past_kv = [[(past[l, 0, h].unsqueeze(0), past[l, 1, h].unsqueeze(0)) for h in range(cfg.n_head)]
                   for l in range(cfg.n_layer)]
        logits, _, presents = gpt(idx, past_kv=past_kv, use_cache=True)
        present = torch.stack([torch.stack([torch.stack([k[0] for k, _ in layer]), torch.stack([v[0] for _, v in layer])])
                               for layer in presents])
        attention = torch.stack([torch.stack([h.attention[0, -1] for h in block.sa.heads]) for block in gpt.blocks])
        return logits, present, attention


def empty_past(cfg):
    return torch.zeros(cfg.n_layer, 2, cfg.n_head, 0, cfg.n_embd // cfg.n_head)


def pack(presents):
    """PyTorch cache (per layer, per head (k, v)) -> (n_layer, 2, n_head, P, head_size), batch item 0."""
    return torch.stack([torch.stack([torch.stack([k[0] for k, _ in l]), torch.stack([v[0] for _, v in l])])
                        for l in presents])


def check(name, diff):
    status = "ok" if diff < TOL else "FAILED"
    print(f"  {name}: max abs diff {diff:.2e} ({status})")
    if not diff < TOL:
        raise SystemExit(f"check failed: {name}")


@torch.no_grad()
def verify(model, meta, session):
    cfg = model.config
    ids = torch.randint(0, cfg.vocab_size, (1, cfg.block_size), generator=torch.Generator().manual_seed(0))

    print("plain model (empty past) vs PyTorch:")
    for T in (1, 37, cfg.block_size):
        logits, _ = model(ids[:, :T])
        got_logits, got_present, _ = session.run(None, {"idx": ids[:, :T].numpy(), "past": empty_past(cfg).numpy()})
        check(f"T={T} logits", np.abs(got_logits - logits.numpy()).max())

    positions = sorted({min(p, cfg.block_size - 1) for p in (1, 50, 300, 511)})
    print("a) cached step vs full window (PyTorch):")
    for p in positions:
        full, _ = model(ids[:, :p + 1])
        _, _, past = model(ids[:, :p], use_cache=True)
        step, _, _ = model(ids[:, p:p + 1], past_kv=past, use_cache=True)
        check(f"position {p}", (step[0, -1] - full[0, -1]).abs().max().item())

    print("c) ONNX cached path vs PyTorch cached path:")
    for p in positions:
        _, _, past = model(ids[:, :p], use_cache=True)
        step, _, present = model(ids[:, p:p + 1], past_kv=past, use_cache=True)
        _, ort_past, _ = session.run(None, {"idx": ids[:, :p].numpy(), "past": empty_past(cfg).numpy()})
        ort_step, ort_present, _ = session.run(None, {"idx": ids[:, p:p + 1].numpy(), "past": ort_past})
        check(f"position {p} logits", np.abs(ort_step[0, -1] - step[0, -1].numpy()).max())
        check(f"position {p} present", np.abs(ort_present - pack(present).numpy()).max())

    print("b) cached vs uncached generation (PyTorch, fixed seeds):")
    poets = demo_poets(meta)[:3] or meta["poets"][:3]
    for seed, poet in zip((1, 2, 3), poets):
        lang = "fa" if meta.get("format", 1) >= 2 and poet.get("persian_couplets") else "ur"
        poems = []
        for use_cache in (True, False):
            torch.manual_seed(seed)
            poems.append(write_poem(model, meta, poet, couplets=3, lang=lang, use_cache=use_cache))
        same = poems[0] == poems[1]
        length = sum(len(l) + 1 for l in poems[0])
        print(f"  seed {seed}, {poet['name']} [{lang}], {length} characters: {'identical' if same else 'DIFFERENT'}")
        if not same:
            raise SystemExit(f"check failed: generation differs for seed {seed}\n{poems[0]}\n{poems[1]}")


def export(ckpt_path, out_dir):
    model, meta = load_model(ckpt_path, "cpu")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.keep_attention(True)
    wrapper = CachedStep(model).eval()
    cfg = model.config

    os.makedirs(out_dir, exist_ok=True)
    onnx_path = os.path.join(out_dir, "model.onnx")
    example_idx = torch.randint(0, cfg.vocab_size, (1, 3))
    example_past = torch.randn(cfg.n_layer, 2, cfg.n_head, 5, cfg.n_embd // cfg.n_head)
    torch.onnx.export(wrapper, (example_idx, example_past), onnx_path,
                      input_names=["idx", "past"], output_names=["logits", "present", "attention"],
                      dynamic_axes={"idx": {1: "T"}, "past": {3: "P"}, "logits": {1: "T"},
                                    "present": {3: "PT"}, "attention": {2: "PT"}},
                      opset_version=17, dynamo=False)
    print(f"wrote {onnx_path} ({os.path.getsize(onnx_path) / 1e6:.1f} MB)")

    import onnxruntime as ort
    verify(model, meta, ort.InferenceSession(onnx_path))
    model.keep_attention(False)

    web_meta = {
        "itos": [meta["itos"][i] for i in range(meta["vocab_size"])],
        "poets": demo_poets(meta),
        "format": meta.get("format", 1),
        "config": ckpt["config"],
        "params": sum(v.numel() for k, v in ckpt["model"].items() if not k.endswith("tril")),
        "couplets": sum(p["couplets"] for p in meta["poets"]),
        "val_loss": ckpt["val_loss"],
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(web_meta, f, ensure_ascii=False)
    print(f"wrote {os.path.join(out_dir, 'meta.json')}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="out-full/ckpt.pt")
    p.add_argument("--out_dir", default=os.path.join(HERE, "web"))
    args = p.parse_args()
    export(args.ckpt, args.out_dir)


if __name__ == "__main__":
    main()
