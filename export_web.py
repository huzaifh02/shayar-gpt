"""
Export a checkpoint for the in-browser demo in web/ (ONNX Runtime Web).

    python export_web.py --ckpt out-full/ckpt.pt

Writes web/model.onnx and web/meta.json. The ONNX graph takes token ids (1, T) and returns
  logits     (1, vocab_size)        next-character scores for the last position only
  attention  (n_layer, n_head, T)   attention of the last position over every position
Returning only the last position keeps each generation step's output tiny.
"""

import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

from sample import demo_poets, load_model

HERE = os.path.dirname(os.path.abspath(__file__))


class LastPosition(nn.Module):
    """Same computation as GPT.forward, but also collects each head's attention for the last position."""

    def __init__(self, gpt):
        super().__init__()
        self.gpt = gpt

    def forward(self, idx):
        gpt = self.gpt
        T = idx.shape[1]
        x = gpt.token_embedding_table(idx) + gpt.position_embedding_table(torch.arange(T, device=idx.device))
        last_rows = []
        for block in gpt.blocks:
            h = block.ln1(x)
            outs = []
            for head in block.sa.heads:
                k, q, v = head.key(h), head.query(h), head.value(h)
                wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5
                wei = wei.masked_fill(head.tril[:T, :T] == 0, float("-inf"))
                wei = F.softmax(wei, dim=-1)
                outs.append(wei @ v)
                last_rows.append(wei[0, -1, :])
            x = x + block.sa.proj(torch.cat(outs, dim=-1))
            x = x + block.ffwd(block.ln2(x))
        logits = gpt.lm_head(gpt.ln_f(x[:, -1, :]))
        cfg = gpt.config
        attention = torch.stack(last_rows).view(cfg.n_layer, cfg.n_head, T)
        return logits, attention


def export(ckpt_path, out_dir):
    model, meta = load_model(ckpt_path, "cpu")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    wrapper = LastPosition(model).eval()
    cfg = model.config

    os.makedirs(out_dir, exist_ok=True)
    onnx_path = os.path.join(out_dir, "model.onnx")
    example = torch.randint(0, cfg.vocab_size, (1, 16))
    torch.onnx.export(wrapper, (example,), onnx_path, input_names=["idx"], output_names=["logits", "attention"],
                      dynamic_axes={"idx": {1: "T"}, "attention": {2: "T"}}, opset_version=17, dynamo=False)

    import onnxruntime as ort
    session = ort.InferenceSession(onnx_path)
    for T in (1, 37, cfg.block_size):
        ids = torch.randint(0, cfg.vocab_size, (1, T))
        with torch.no_grad():
            ref_logits, ref_attn = wrapper(ids)
            full_logits, _ = model(ids)
        got_logits, got_attn = session.run(None, {"idx": ids.numpy()})
        assert np.allclose(got_logits, ref_logits.numpy(), atol=1e-4), "logits mismatch"
        assert np.allclose(got_attn, ref_attn.numpy(), atol=1e-5), "attention mismatch"
        assert torch.allclose(ref_logits, full_logits[:, -1, :], atol=1e-4), "wrapper differs from GPT.forward"
    print(f"wrote {onnx_path} ({os.path.getsize(onnx_path) / 1e6:.1f} MB), outputs match PyTorch")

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
