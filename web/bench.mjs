// Same benchmark as bench.py, but through shayar.js under onnxruntime-node (the browser's generation code).
//   cd web && npm install --no-save onnxruntime-node && node bench.mjs
// First checks that cached and uncached generation write identical poems for fixed seeds.
import ort from "onnxruntime-node";
import fs from "fs";
import { emptyPast, generatePoem, makeRng, makeVocab } from "./shayar.js";

const dir = new URL(".", import.meta.url).pathname;
const meta = JSON.parse(fs.readFileSync(dir + "meta.json", "utf8"));
const cfg = meta.config;
const vocab = makeVocab(meta);
const session = await ort.InferenceSession.create(dir + "model.onnx");
const RUNS = 20, WARMUP = 3;

async function poem(poet, lang, seed, useCache) {
  let r;
  for await (r of generatePoem({ ort, session, meta, vocab, poet, lang, prompt: "", couplets: 3,
    temperature: 0.8, topK: 20, rng: makeRng(seed), useCache })) {}
  return r.lines.join("\n");
}

console.log("cached vs uncached generation (shayar.js):");
for (const [i, poet] of meta.poets.slice(0, 3).entries()) {
  const lang = (meta.format || 1) >= 2 && poet.persian_couplets ? "fa" : "ur";
  const t0 = performance.now();
  const cached = await poem(poet, lang, i + 1, true);
  const t1 = performance.now();
  const uncached = await poem(poet, lang, i + 1, false);
  const t2 = performance.now();
  console.log(`  seed ${i + 1}, ${poet.name} [${lang}]: ${cached === uncached ? "identical" : "DIFFERENT"}`
    + ` (cached ${((t1 - t0) / 1000).toFixed(1)} s, uncached ${((t2 - t1) / 1000).toFixed(1)} s)`);
  if (cached !== uncached) throw new Error(`generation differs for seed ${i + 1}`);
}

const ids = (n) => new ort.Tensor("int64", BigInt64Array.from({ length: n }, (_, i) => BigInt((i * 7919) % cfg.vocab_size)), [1, n]);
async function timeMs(feeds) {
  for (let i = 0; i < WARMUP; i++) await session.run(feeds, ["logits"]);
  const t0 = performance.now();
  for (let i = 0; i < RUNS; i++) await session.run(feeds, ["logits"]);
  return (performance.now() - t0) / RUNS;
}

console.log(`\nonnxruntime-node, ${RUNS} runs after ${WARMUP} warmup runs`);
console.log("context  uncached ms/char  cached ms/char  uncached char/s  cached char/s  speed-up");
for (const ctx of [64, 256, 512]) {
  const full = await timeMs({ idx: ids(ctx), past: emptyPast(ort, cfg) });
  const { present } = await session.run({ idx: ids(ctx - 1), past: emptyPast(ort, cfg) }, ["present"]);
  const step = await timeMs({ idx: ids(1), past: present });
  console.log(`${String(ctx).padStart(7)}  ${full.toFixed(2).padStart(16)}  ${step.toFixed(2).padStart(14)}  `
    + `${(1000 / full).toFixed(0).padStart(15)}  ${(1000 / step).toFixed(0).padStart(13)}  ${(full / step).toFixed(1).padStart(7)}x`);
}
