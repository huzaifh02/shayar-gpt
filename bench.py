"""
Benchmark one generation step with and without the KV cache (onnxruntime, CPU).

    python export_web.py --ckpt out-full/ckpt.pt   # writes web/model.onnx
    python bench.py

Uncached: the model reruns the whole context of C characters to predict the next one.
Cached: the model runs one new character against a cache of the previous C - 1.
"""

import argparse
import json
import os
import time

import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))


def time_ms(session, feeds, runs, warmup):
    for _ in range(warmup):
        session.run(["logits"], feeds)
    t0 = time.perf_counter()
    for _ in range(runs):
        session.run(["logits"], feeds)
    return (time.perf_counter() - t0) / runs * 1000


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--web_dir", default=os.path.join(HERE, "web"))
    p.add_argument("--runs", type=int, default=20)
    p.add_argument("--warmup", type=int, default=3)
    args = p.parse_args()

    cfg = json.load(open(os.path.join(args.web_dir, "meta.json"), encoding="utf-8"))["config"]
    session = ort.InferenceSession(os.path.join(args.web_dir, "model.onnx"), providers=["CPUExecutionProvider"])
    head_size = cfg["n_embd"] // cfg["n_head"]
    empty = np.zeros((cfg["n_layer"], 2, cfg["n_head"], 0, head_size), dtype=np.float32)
    rng = np.random.default_rng(0)

    print(f"onnxruntime {ort.__version__} on CPU, {args.runs} runs after {args.warmup} warmup runs\n")
    print(f"{'context':>8} {'uncached ms/char':>17} {'cached ms/char':>15} {'uncached char/s':>16} {'cached char/s':>14} {'speed-up':>9}")
    for ctx in (64, 256, 512):
        ids = rng.integers(0, cfg["vocab_size"], (1, ctx), dtype=np.int64)
        full = time_ms(session, {"idx": ids, "past": empty}, args.runs, args.warmup)
        _, past, _ = session.run(None, {"idx": ids[:, :-1], "past": empty})
        step = time_ms(session, {"idx": ids[:, -1:], "past": past}, args.runs, args.warmup)
        print(f"{ctx:>8} {full:>17.2f} {step:>15.2f} {1000 / full:>16.0f} {1000 / step:>14.0f} {full / step:>8.1f}x")

    size = cfg["n_layer"] * 2 * cfg["block_size"] * cfg["n_embd"] * 4
    print(f"\nfull cache (n_layer * 2 * block_size * n_embd * 4 bytes): {size:,} bytes = {size / 2**20:.1f} MiB")


if __name__ == "__main__":
    main()
