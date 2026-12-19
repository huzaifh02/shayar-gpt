// Shayar-GPT generation logic for ONNX Runtime (browser: onnxruntime-web, tests: onnxruntime-node).
// Mirrors write_poem() in sample.py.

export function makeRng(seed) {
  if (!seed || seed <= 0) return Math.random;
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function makeVocab(meta) {
  const stoi = new Map(meta.itos.map((ch, i) => [ch, i]));
  return { stoi, itos: meta.itos, encode: (s) => [...s].map((c) => stoi.get(c)) };
}

function idsTensor(ort, ids) {
  return new ort.Tensor("int64", BigInt64Array.from(ids, (i) => BigInt(i)), [1, ids.length]);
}

// The graph takes a key/value cache `past` of shape (n_layer, 2, n_head, P, head_size); P = 0 means no cache.
export function emptyPast(ort, config) {
  return new ort.Tensor("float32", new Float32Array(0), [config.n_layer, 2, config.n_head, 0, config.n_embd / config.n_head]);
}

function lastRow(logits) {
  const [, T, V] = logits.dims;
  return logits.data.subarray((T - 1) * V, T * V);
}

// Uncached: reruns the whole window (up to blockSize ids) every step.
export async function nextLogits(ort, session, ids, blockSize, config) {
  const ctx = ids.slice(-blockSize);
  const out = await session.run({ idx: idsTensor(ort, ctx), past: emptyPast(ort, config) }, ["logits"]);
  return lastRow(out.logits);
}

// KV cache: runs only the ids not yet in `cache` ({ start, len, past }, empty object for a new poem).
// The cache covers ids[start, start + len). When it would grow past blockSize it is rebuilt from the
// last blockSize / 2 ids, because positions are absolute within the window (same as GPT.next_logits_cached).
export async function nextLogitsCached(ort, session, ids, blockSize, config, cache) {
  let start = cache.start ?? 0;
  let len = cache.len ?? 0;
  let past = cache.past ?? emptyPast(ort, config);
  if (len + (ids.length - start - len) > blockSize) {
    start = ids.length - Math.min(ids.length, Math.floor(blockSize / 2));
    len = 0;
    past = emptyPast(ort, config);
  }
  const feed = ids.slice(start + len);
  const out = await session.run({ idx: idsTensor(ort, feed), past }, ["logits", "present"]);
  Object.assign(cache, { start, len: len + feed.length, past: out.present });
  return lastRow(out.logits);
}

export function sampleToken(logits, temperature, topK, rng, banned = []) {
  const t = Math.max(temperature, 1e-5);
  const scaled = Array.from(logits, (v) => v / t);
  for (const i of banned) scaled[i] = -Infinity;
  if (topK && topK < scaled.length) {
    const kth = [...scaled].sort((a, b) => b - a)[topK - 1];
    for (let i = 0; i < scaled.length; i++) if (scaled[i] < kth) scaled[i] = -Infinity;
  }
  const max = Math.max(...scaled);
  const exps = scaled.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  let r = rng() * sum;
  for (let i = 0; i < exps.length; i++) {
    r -= exps[i];
    if (r <= 0) return i;
  }
  return exps.length - 1;
}

// True if ending the current word now would repeat the same word three times in a row (same as sample.py).
export function completesWordLoop(text) {
  const words = text.split("\n").pop().split(" ");
  const partial = words.pop();
  const done = words.filter((w) => w);
  return Boolean(partial) && done.length >= 2 && done.at(-1) === done.at(-2) && done.at(-1) === partial;
}

const MAQTA = "مقطع";

// The tag line the model saw in training: <poet> (format 1) or <poet|lang> / <poet|lang|مقطع> (format 2).
export function coupletTag(meta, poet, lang = "ur", maqta = false) {
  if ((meta.format || 1) < 2) return `<${poet.tag}>`;
  return maqta ? `<${poet.tag}|${lang}|${MAQTA}>` : `<${poet.tag}|${lang}>`;
}

// The exact text the model reads for a poem (same as model_text in sample.py).
export function modelText(meta, poet, lines, lang = "ur") {
  if ((meta.format || 1) < 2) return `\n\n${coupletTag(meta, poet)}\n` + lines.join("\n");
  const n = Math.ceil(lines.length / 2);
  const parts = [];
  for (let i = 0; i < n; i++) parts.push(coupletTag(meta, poet, lang, i === n - 1), ...lines.slice(2 * i, 2 * i + 2));
  return "\n\n" + parts.join("\n");
}

export function cleanPrompt(prompt, vocab) {
  return [...(prompt || "").trim()].filter((c) => vocab.stoi.has(c) && !"<>\n".includes(c)).join("");
}

const linesOf = (text, nLines) => text.split("\n").map((l) => l.trim()).filter(Boolean).slice(0, nLines);

// Yields { lines, done } after every generated character so the page can show the poem as it is written.
// While lines are still missing, the model may not end the poem early (a blank line) or write a tag itself.
// In format 2 the tag line before each couplet is inserted here, with the maqta mark on the last couplet.
// useCache = false reruns the whole window each step (the old path, kept for comparison); the poem is the same.
export async function* generatePoem({ ort, session, meta, vocab, poet, prompt, couplets, temperature, topK, rng, lang = "ur", useCache = true }) {
  const two = (meta.format || 1) >= 2;
  const nLines = 2 * couplets;
  const cleaned = cleanPrompt(prompt, vocab);
  // in the training text every block starts after a blank line
  const ids = vocab.encode(`\n\n${coupletTag(meta, poet, lang, couplets === 1)}\n` + cleaned);
  const newline = vocab.stoi.get("\n");
  const space = vocab.stoi.get(" ");
  const tagChars = [vocab.stoi.get("<"), vocab.stoi.get(">")];
  const blockSize = meta.config.block_size;
  let text = cleaned;
  let linesDone = 0;
  let forced = [];
  const cache = {};   // one per poem: a new poem, poet or language starts from an empty cache

  for (let step = 0; step < nLines * 90; step++) {
    if (forced.length) {
      ids.push(vocab.stoi.get(forced.shift()));
      continue;
    }
    const logits = useCache
      ? await nextLogitsCached(ort, session, ids, blockSize, meta.config, cache)
      : await nextLogits(ort, session, ids, blockSize, meta.config);
    const banned = ids[ids.length - 1] === newline ? [...tagChars, newline] : [...tagChars];
    if (completesWordLoop(text)) banned.push(space, newline);
    const next = sampleToken(logits, temperature, topK, rng, banned);
    ids.push(next);
    text += vocab.itos[next];
    if (next === newline) {
      linesDone++;
      if (two && linesDone < nLines && linesDone % 2 === 0) {
        forced = [...(coupletTag(meta, poet, lang, linesDone / 2 === couplets - 1) + "\n")];
      }
    }
    const finished = linesDone >= nLines;
    yield { lines: linesOf(text, nLines), done: finished };
    if (finished) return;
  }
  yield { lines: linesOf(text, nLines), done: true };
}

// Attention of the character at index `pos` (into ids) over the characters before it.
export async function attentionAt(ort, session, ids, pos, blockSize, config) {
  const start = Math.max(0, pos + 1 - blockSize);
  const window = ids.slice(start, pos + 1);
  const out = await session.run({ idx: idsTensor(ort, window), past: emptyPast(ort, config) }, ["attention"]);
  const [L, H, T] = out.attention.dims;
  return { start, L, H, T, data: out.attention.data };
}

// Average (or pick) layers and heads -> one weight per position in the window.
export function combineAttention(att, layer, head) {
  const { L, H, T, data } = att;
  const layers = layer === "average" ? [...Array(L).keys()] : [Number(layer) - 1];
  const heads = head === "average" ? [...Array(H).keys()] : [Number(head) - 1];
  const w = new Float64Array(T);
  for (const l of layers) for (const h of heads) for (let t = 0; t < T; t++) w[t] += data[(l * H + h) * T + t];
  const n = layers.length * heads.length;
  return Array.from(w, (v) => v / n);
}
