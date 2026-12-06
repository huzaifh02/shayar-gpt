"""
Shayar-GPT demo (Gradio). Runs locally or as a Hugging Face Space.

    python app.py

Model lookup order: $SHAYAR_CKPT, ./shayar-gpt.pt, out-full/ckpt.pt, out-mac/ckpt.pt,
then shayar-gpt.pt downloaded from the Hugging Face repo in $SHAYAR_MODEL_REPO.
"""

import html
import os

import gradio as gr
import torch

from sample import load_model, write_poem

MODEL_REPO = os.environ.get("SHAYAR_MODEL_REPO", "huzaifh02/shayar-gpt")


def find_checkpoint():
    for path in (os.environ.get("SHAYAR_CKPT"), "shayar-gpt.pt", "out-full/ckpt.pt", "out-mac/ckpt.pt"):
        if path and os.path.exists(path):
            return path
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError
    try:
        return hf_hub_download(MODEL_REPO, "shayar-gpt.pt")
    except EntryNotFoundError:
        return hf_hub_download(MODEL_REPO, "ckpt.pt")


DEVICE = "cpu"
CKPT = find_checkpoint()
model, meta = load_model(CKPT, DEVICE)
stoi, itos = meta["stoi"], meta["itos"]
POETS = [p for p in meta["poets"] if p["in_demo"]]
POET_CHOICES = [f"{p['name']}  ·  {p['tag']}" for p in POETS]
N_LAYER, N_HEAD = model.config.n_layer, model.config.n_head

FONT_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Noto+Nastaliq+Urdu:wght@400;600&display=swap');
.urdu { font-family: 'Noto Nastaliq Urdu', 'Jameel Noori Nastaleeq', serif; direction: rtl; text-align: right; }
.poem { font-size: 26px; line-height: 2.6; padding: 8px 16px; }
.poem .couplet { margin-bottom: 18px; }
.attn { font-size: 24px; line-height: 2.8; padding: 8px 16px; }
.attn span { border-radius: 4px; }
.attn .focus { outline: 2px solid #e11d48; }
.attn .tag { font-size: 16px; opacity: 0.85; }
.note { font-size: 13px; opacity: 0.75; }
"""


def poem_html(lines):
    if not lines:
        return "<div class='note'>The model didn't produce a full line. Try again or raise the temperature.</div>"
    parts = []
    for i in range(0, len(lines), 2):
        couplet = "<br>".join(html.escape(l) for l in lines[i:i + 2])
        parts.append(f"<div class='couplet'>{couplet}</div>")
    return f"<div class='urdu poem'>{''.join(parts)}</div>"


def generate(poet_choice, prompt, couplets, temperature, top_k, seed):
    poet = POETS[POET_CHOICES.index(poet_choice)]
    if seed and int(seed) > 0:
        torch.manual_seed(int(seed))
    lines = write_poem(model, meta, poet, prompt or "", int(couplets), float(temperature), int(top_k), DEVICE)
    text = f"\n\n<{poet['tag']}>\n" + "\n".join(lines)
    n_header = len(f"\n\n<{poet['tag']}>\n")
    n_chars = max(1, len(text) - n_header)
    slider = gr.update(minimum=1, maximum=n_chars, value=n_chars, step=1, interactive=True)
    state = {"text": text, "n_header": n_header}
    return poem_html(lines), state, slider, attention_html(state, n_chars, "average", "average")


@torch.no_grad()
def attention_html(state, position, layer_choice, head_choice):
    if not state:
        return ""
    text, n_header = state["text"], state["n_header"]
    pos = n_header + int(position) - 1                      # index of the focus character in text
    start = max(0, pos + 1 - model.config.block_size)
    ids = torch.tensor([[stoi[c] for c in text[start:pos + 1]]], device=DEVICE)

    model.keep_attention(True)
    model(ids)
    maps = torch.stack(model.attention_maps())               # (n_layer, n_head, T, T)
    model.keep_attention(False)

    maps = maps[:, :, -1, :]                                 # attention from the focus character: (n_layer, n_head, T)
    maps = maps.mean(0) if layer_choice == "average" else maps[int(layer_choice) - 1]
    raw = maps.mean(0) if head_choice == "average" else maps[int(head_choice) - 1]
    weights = (raw / raw.max()).tolist()

    tag = text[2:n_header - 1]
    tag_share = sum(raw[i - start].item() for i in range(max(start, 2), n_header - 1))
    tag_shade = min(1.0, tag_share / raw.max().item())

    out = [f"<div><span class='tag' style='background: rgba(225,29,72,{tag_shade:.2f})'>"
           f"{html.escape(tag)}</span> <span class='note' dir='ltr' style='display: inline-block'>"
           f"{tag_share * 100:.0f}% of attention</span></div><div>"]
    for i in range(n_header, pos + 1):
        ch = text[i]
        if ch == "\n":
            out.append("</div><div>")
            continue
        w = weights[i - start] if i >= start else 0.0
        cls = " class='focus'" if i == pos else ""
        out.append(f"<span{cls} style='background: rgba(225,29,72,{w:.2f})'>{html.escape(ch)}</span>")
    out.append("</div>")
    focus = text[pos] if text[pos] != " " else "space"
    caption = (f"<div class='note'>Focus character: <b>{html.escape(focus)}</b> (outlined). Darker means more "
               f"attention. Only earlier characters can be seen, because of the causal mask.</div>")
    return f"<div class='urdu attn'>{''.join(out)}</div>{caption}"


with gr.Blocks(title="Shayar-GPT") as demo:
    gr.HTML(f"<style>{FONT_CSS}</style>")
    gr.Markdown(
        "# Shayar-GPT · شاعر جی پی ٹی\n"
        f"A {model.num_params() / 1e6:.1f}M-parameter GPT **built and trained from scratch** on "
        f"{sum(p['couplets'] for p in meta['poets']):,} Urdu couplets. It writes one character at a time, "
        "in the style of the poet you choose. Built following Andrej Karpathy's *Let's build GPT*."
    )
    with gr.Row():
        with gr.Column(scale=1):
            poet = gr.Dropdown(POET_CHOICES, value=POET_CHOICES[[p["id"] for p in POETS].index("ghalib")]
                               if any(p["id"] == "ghalib" for p in POETS) else POET_CHOICES[0], label="Poet")
            prompt = gr.Textbox(label="First line (optional, in Urdu)", placeholder="ہزاروں خواہشیں ایسی",
                                rtl=True)
            couplets = gr.Slider(1, 5, value=2, step=1, label="Couplets")
            temperature = gr.Slider(0.3, 1.5, value=0.8, step=0.05, label="Temperature (creativity)")
            top_k = gr.Slider(1, 56, value=20, step=1, label="Top-k")
            seed = gr.Number(value=0, precision=0, label="Seed (0 = random)")
            btn = gr.Button("Write", variant="primary")
        with gr.Column(scale=2):
            poem = gr.HTML(label="Poem")
    gr.Markdown("### What did the model look at?\nPick a character in the poem and see how much attention it "
                "paid to every earlier character, including the poet tag.")
    state = gr.State(None)
    with gr.Row():
        position = gr.Slider(1, 2, value=1, step=1, label="Character position in the poem", interactive=False)
        layer = gr.Dropdown(["average"] + [str(i) for i in range(1, N_LAYER + 1)], value="average", label="Layer")
        head = gr.Dropdown(["average"] + [str(i) for i in range(1, N_HEAD + 1)], value="average", label="Head")
    attn = gr.HTML()
    gr.Markdown(
        "<div class='note'>Poetry data: <a href='https://www.rekhta.org'>Rekhta</a> via "
        "<a href='https://github.com/amir9ume/urdu_ghazals_rekhta'>amir9ume/urdu_ghazals_rekhta</a> and "
        "<a href='https://huggingface.co/datasets/Khurram123/urdu-poetry-mega-corpus'>urdu-poetry-mega-corpus</a>. "
        "Generated verse is machine-made and often doesn't scan or make sense. That's part of the fun.</div>"
    )

    btn.click(generate, [poet, prompt, couplets, temperature, top_k, seed], [poem, state, position, attn])
    for control in (position, layer, head):
        control.change(attention_html, [state, position, layer, head], attn)


if __name__ == "__main__":
    demo.launch()
