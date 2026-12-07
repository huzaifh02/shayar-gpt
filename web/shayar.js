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

export async function nextLogits(ort, session, ids, blockSize) {
  const ctx = ids.slice(-blockSize);
  const out = await session.run({ idx: idsTensor(ort, ctx) }, ["logits"]);
  return out.logits.data;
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

export function headerFor(poet) {
  // in the training text every tag follows a blank line
  return `\n\n<${poet.tag}>\n`;
}

export function cleanPrompt(prompt, vocab) {
  return [...(prompt || "").trim()].filter((c) => vocab.stoi.has(c) && !"<>\n".includes(c)).join("");
}

export function parseLines(text, nLines) {
  const lines = [];
  for (const raw of text.split("\n")) {
    if (raw.includes("<") || (!raw.trim() && lines.length)) break;
    const line = raw.replaceAll(">", "").trim();
    if (line) lines.push(line);
    if (lines.length === nLines) break;
  }
  return lines;
}

// Yields { lines, done, ids } after every generated character so the page can show the poem as it is written.
// While lines are still missing, the model may not end the poem early (a blank line) or start a new poet tag.
export async function* generatePoem({ ort, session, meta, vocab, poet, prompt, couplets, temperature, topK, rng }) {
  const header = headerFor(poet);
  const nLines = 2 * couplets;
  const ids = vocab.encode(header + cleanPrompt(prompt, vocab));
  const newline = vocab.stoi.get("\n");
  const space = vocab.stoi.get(" ");
  const tagChars = [vocab.stoi.get("<"), vocab.stoi.get(">")];
  const blockSize = meta.config.block_size;
  let text = ids.slice(header.length).map((i) => vocab.itos[i]).join("");
  let linesDone = 0;

  for (let step = 0; step < nLines * 70; step++) {
    const logits = await nextLogits(ort, session, ids, blockSize);
    const banned = ids[ids.length - 1] === newline ? [...tagChars, newline] : [...tagChars];
    if (completesWordLoop(text)) banned.push(space, newline);
    const next = sampleToken(logits, temperature, topK, rng, banned);
    ids.push(next);
    text += vocab.itos[next];
    if (next === newline) linesDone++;
    const finished = linesDone >= nLines;
    yield { lines: parseLines(text, nLines), done: finished, ids };
    if (finished) return;
  }
  yield { lines: parseLines(text, nLines), done: true, ids };
}

// Attention of the character at index `pos` (into ids) over the characters before it.
export async function attentionAt(ort, session, ids, pos, blockSize) {
  const start = Math.max(0, pos + 1 - blockSize);
  const window = ids.slice(start, pos + 1);
  const out = await session.run({ idx: idsTensor(ort, window) }, ["attention"]);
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
