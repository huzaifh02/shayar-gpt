import {
  attentionAt, combineAttention, generatePoem, headerFor, makeRng, makeVocab,
} from "./shayar.js";

const $ = (id) => document.getElementById(id);
const escapeHtml = (s) => s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

const ort = window.ort;
let session, meta, vocab;
let current = null;   // { ids, header } of the last generated poem

function bindSlider(id, fmt = (v) => v) {
  const el = $(id), out = $(`${id}-val`);
  const update = () => { out.textContent = fmt(el.value); };
  el.addEventListener("input", update);
  update();
}

function renderPoem(lines, writing) {
  if (!lines.length) {
    $("poem").innerHTML = writing ? "" : "<div class='placeholder'>The model didn't produce a full line. Try again or raise the temperature.</div>";
    return;
  }
  const parts = [];
  for (let i = 0; i < lines.length; i += 2) {
    parts.push(`<div class="couplet">${lines.slice(i, i + 2).map(escapeHtml).join("<br>")}</div>`);
  }
  $("poem").innerHTML = parts.join("");
}

async function write() {
  const poet = meta.poets[Number($("poet").value)];
  const btn = $("write");
  btn.disabled = true;
  btn.textContent = "Writing…";
  $("status").textContent = "";
  const t0 = performance.now();
  let result;
  for await (result of generatePoem({
    ort, session, meta, vocab, poet,
    prompt: $("prompt").value,
    couplets: Number($("couplets").value),
    temperature: Number($("temperature").value),
    topK: Number($("topk").value),
    rng: makeRng(Number($("seed").value)),
  })) {
    renderPoem(result.lines, !result.done);
  }
  const header = headerFor(poet);
  const text = header + result.lines.join("\n");
  current = { ids: vocab.encode(text), header };
  const n = text.length - header.length;
  const pos = $("position");
  pos.max = Math.max(1, n);
  pos.value = Math.max(1, n);
  pos.disabled = n < 1;
  $("status").textContent = `${n} characters in ${((performance.now() - t0) / 1000).toFixed(1)} s`;
  btn.disabled = false;
  btn.textContent = "Write";
  await showAttention();
}

async function showAttention() {
  if (!current) return;
  const { ids, header } = current;
  const n = ids.length - header.length;
  if (n < 1) { $("attn").innerHTML = ""; return; }
  const position = Math.min(Number($("position").value), n);
  $("position-val").textContent = `${position} / ${n}`;
  const pos = header.length + position - 1;
  const att = await attentionAt(ort, session, ids, pos, meta.config.block_size);
  const raw = combineAttention(att, $("layer").value, $("head").value);
  const max = Math.max(...raw);
  const weightAt = (i) => (i >= att.start ? raw[i - att.start] : 0);

  let tagShare = 0;
  for (let i = 2; i < header.length - 1; i++) tagShare += weightAt(i);
  const tag = header.slice(2, header.length - 1);
  const html = [`<div><span class="tag" style="background: rgba(190,18,60,${Math.min(1, tagShare / max).toFixed(2)})">${escapeHtml(tag)}</span>`
    + ` <span class="note" dir="ltr" style="display: inline-block">${Math.round(tagShare * 100)}% of attention</span></div><div>`];
  for (let i = header.length; i <= pos; i++) {
    const ch = vocab.itos[ids[i]];
    if (ch === "\n") { html.push("</div><div>"); continue; }
    const cls = i === pos ? ' class="focus"' : "";
    html.push(`<span${cls} style="background: rgba(190,18,60,${(weightAt(i) / max).toFixed(2)})">${escapeHtml(ch)}</span>`);
  }
  html.push("</div>");
  $("attn").innerHTML = html.join("");
}

async function init() {
  meta = await (await fetch("meta.json")).json();
  vocab = makeVocab(meta);
  const cfg = meta.config;
  $("lead").innerHTML = `A ${(meta.params / 1e6).toFixed(1)}M-parameter GPT <b>built and trained from scratch</b> on `
    + `${meta.couplets.toLocaleString()} Urdu couplets. It writes one character at a time, in the style of the poet you pick. `
    + `The model runs entirely in your browser.`;

  const poetSelect = $("poet");
  meta.poets.forEach((p, i) => poetSelect.add(new Option(`${p.name}  ·  ${p.tag}`, i)));
  const ghalib = meta.poets.findIndex((p) => p.id === "ghalib");
  if (ghalib >= 0) poetSelect.value = ghalib;
  for (const [id, n] of [["layer", cfg.n_layer], ["head", cfg.n_head]]) {
    $(id).add(new Option("average", "average"));
    for (let i = 1; i <= n; i++) $(id).add(new Option(String(i), String(i)));
  }
  bindSlider("couplets");
  bindSlider("temperature", (v) => Number(v).toFixed(2));
  bindSlider("topk");
  $("topk").max = meta.itos.length;

  ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
  session = await ort.InferenceSession.create("model.onnx", { executionProviders: ["wasm"] });
  const btn = $("write");
  btn.disabled = false;
  btn.textContent = "Write";
  btn.addEventListener("click", write);
  for (const id of ["position", "layer", "head"]) $(id).addEventListener("input", showAttention);
}

init().catch((err) => {
  $("write").textContent = "Couldn't load the model";
  $("status").textContent = String(err);
  console.error(err);
});
