import {
  attentionAt, combineAttention, generatePoem, makeRng, makeVocab, modelText,
} from "./shayar.js";

const $ = (id) => document.getElementById(id);
const escapeHtml = (s) => s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

const ort = window.ort;
// open the page with ?cache=0 to run without the KV cache, for comparison
const useCache = new URLSearchParams(location.search).get("cache") !== "0";
let session, meta, vocab;
let current = null;   // { text, ids, focus } of the last generated poem

const hasPersian = (poet) => (meta.format || 1) >= 2 && (poet.persian_couplets || 0) > 0;

// [start, end) offsets of each line of text, skipping the two leading line breaks
function lineSpans(text) {
  const spans = [];
  let start = 2;
  for (const line of text.slice(2).split("\n")) {
    spans.push([start, start + line.length]);
    start += line.length + 1;
  }
  return spans;
}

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

function updateLang() {
  const ok = hasPersian(meta.poets[Number($("poet").value)]);
  $("lang").disabled = !ok;
  if (!ok) $("lang").value = "ur";
}

async function write() {
  const poet = meta.poets[Number($("poet").value)];
  const lang = $("lang").value;
  const btn = $("write");
  btn.disabled = true;
  btn.textContent = "Writing…";
  $("status").textContent = "";
  const t0 = performance.now();
  let result;
  for await (result of generatePoem({
    ort, session, meta, vocab, poet, lang, useCache,
    prompt: $("prompt").value,
    couplets: Number($("couplets").value),
    temperature: Number($("temperature").value),
    topK: Number($("topk").value),
    rng: makeRng(Number($("seed").value)),
  })) {
    renderPoem(result.lines, !result.done);
  }
  const text = modelText(meta, poet, result.lines, lang);
  // only characters of the poem itself (not tag lines or line breaks) can be picked in the attention view
  const focus = [];
  for (const [s, e] of lineSpans(text)) if (!text.startsWith("<", s)) for (let i = s; i < e; i++) focus.push(i);
  current = { text, ids: vocab.encode(text), focus };
  const pos = $("position");
  pos.max = Math.max(1, focus.length);
  pos.value = Math.max(1, focus.length);
  pos.disabled = !focus.length;
  $("status").textContent = `${focus.length} characters in ${((performance.now() - t0) / 1000).toFixed(1)} s`;
  btn.disabled = false;
  btn.textContent = "Write";
  await showAttention();
}

async function showAttention() {
  if (!current || !current.focus.length) { $("attn").innerHTML = ""; return; }
  const { text, ids, focus } = current;
  const position = Math.min(Number($("position").value), focus.length);
  $("position-val").textContent = `${position} / ${focus.length}`;
  const pos = focus[position - 1];
  const att = await attentionAt(ort, session, ids, pos, meta.config.block_size, meta.config);
  const raw = combineAttention(att, $("layer").value, $("head").value);
  const max = Math.max(...raw);
  const weightAt = (i) => (i >= att.start ? raw[i - att.start] : 0);

  const html = [];
  for (const [s, e] of lineSpans(text)) {
    if (s > pos) break;
    if (text.startsWith("<", s)) {
      let share = 0;
      for (let i = s; i < e; i++) share += weightAt(i);
      html.push(`<div><span class="tag" style="background: rgba(190,18,60,${Math.min(1, share / max).toFixed(2)})">`
        + `${escapeHtml(text.slice(s, e))}</span> <span class="note" dir="ltr" style="display: inline-block">`
        + `${Math.round(share * 100)}% of attention</span></div>`);
      continue;
    }
    const spans = [];
    for (let i = s; i < Math.min(e, pos + 1); i++) {
      const cls = i === pos ? ' class="focus"' : "";
      spans.push(`<span${cls} style="background: rgba(190,18,60,${(weightAt(i) / max).toFixed(2)})">${escapeHtml(text[i])}</span>`);
    }
    html.push(`<div>${spans.join("")}</div>`);
  }
  $("attn").innerHTML = html.join("");
}

async function init() {
  meta = await (await fetch("meta.json")).json();
  vocab = makeVocab(meta);
  const cfg = meta.config;
  $("lead").innerHTML = `A ${(meta.params / 1e6).toFixed(1)}M-parameter GPT <b>built and trained from scratch</b> on `
    + `${meta.couplets.toLocaleString()} Urdu and Persian couplets. It writes one character at a time, in the style of the poet you pick. `
    + `The model runs entirely in your browser.`;

  const poetSelect = $("poet");
  meta.poets.forEach((p, i) => poetSelect.add(new Option(`${p.name}  ·  ${p.tag}`, i)));
  poetSelect.addEventListener("change", updateLang);
  updateLang();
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
