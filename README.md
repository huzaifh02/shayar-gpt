# Shayar-GPT · شاعر جی پی ٹی

**A GPT built and trained from scratch that writes Urdu poetry in the style of Ghalib, Iqbal, Faiz, Meer, Jaun Elia and 23 other poets.**

No pretrained weights, no fine-tuning of someone else's model: the tokenizer, the Transformer and the training loop are all written here in plain PyTorch, following Andrej Karpathy's [*Let's build GPT: from scratch, in code, spelled out*](https://www.youtube.com/watch?v=kCc8FmEb1nY).

- **Live demo:** [huggingface.co/spaces/huzaifh02/shayar-gpt](https://huggingface.co/spaces/huzaifh02/shayar-gpt). The model runs entirely in your browser.
- **Model weights:** [huggingface.co/huzaifh02/shayar-gpt](https://huggingface.co/huzaifh02/shayar-gpt) (PyTorch and ONNX)

![Shayar-GPT demo](assets/demo.png)

## What makes it different

- **Pick a poet.** Every training example starts with a poet tag like `<غالب>`. At generation time you start with the tag of the poet you want, and the model continues in that voice. No architecture change is needed: the tag is just more characters the model learns from. [`eval_poets.py`](eval_poets.py) measures that it actually works: held-out poems get a lower loss with the correct tag than with a wrong one.
- **Writes in couplets (sher).** Poems are stored as tag, then pairs of lines (misre), up to five couplets per block, so the model learns the two-line structure and some of the rhyme (radif and qafiya) running through a ghazal.
- **See what it looks at.** The demo shows, for any character of a generated poem, how much attention it paid to every earlier character, including the poet tag.
- **Runs in your browser.** The model is exported to ONNX and runs with ONNX Runtime Web, so the demo is a static page with no server: a 2-couplet poem takes about 3 seconds on a laptop.
- **One merged, cleaned corpus.** Two public Rekhta-derived datasets, deduplicated and normalized (look-alike Arabic letters merged, diacritics removed).

## Sample output

From the 3.2M-parameter `mac` model (validation loss 1.63), temperature 0.75, unedited:

**Mirza Ghalib · غالب**
```
یاد آب سے شراب خیال ہے دل کیا
شاعر کا ہے شراب تو منظر آئے
```

**Jaun Elia · جون ایلیا**
```
یاد آئینے میں ہمیں میں نے دیکھا کوئی دی نہ اتنی تمنا
یہ کسی کوئی بات کل تو کہ چھوڑی ہے کہ اپنے آج سے کیا اسے
```

**Allama Iqbal · اقبال**, which sometimes switches to **Persian**, because a large part of Iqbal's work is in Persian and the model learned that from the tag alone:
```
پای افشان سازد خون از نیشتند
از تر سینہ از کم نار خواہد
```

**Iqbal, continuing a famous first line** (`--prompt "خودی کو کر بلند اتنا"`):
```
خودی کو کر بلند اتنا اس کا دل
نامہ کر آن دل کی پیر کند ہے تو پیر
```

The words are real Urdu and the lines have the length and feel of a misra, but the meaning wanders. That's expected from a model that has only ever seen 2.3 million characters and knows nothing but next-character prediction. The 10.8M `full` model trained on Colab does better (validation loss 1.47 vs 1.63).

## Results

![training loss](assets/loss-mac.png)

| | `mac` model (3.2M params, Apple M1, 13 minutes) | `full` model (10.8M params, Colab T4, 5,000 steps) |
| :--- | :---: | :---: |
| Loss at start (guessing among 56 characters would give 4.03) | 4.05 | 4.05 |
| Final train loss | 1.60 | 1.38 |
| Final validation loss | 1.63 | **1.474** |

The full model reaches about the same validation loss as Karpathy's identical model on Tiny Shakespeare (1.47). Its Colab session disconnected partway through, and training resumed from the checkpoint in Google Drive at step 4,251.

**Does the poet tag work?** On 500 held-out blocks, `eval_poets.py` gives a loss of **1.672 with the correct poet tag** vs **1.711 with a random wrong one**, and the correct tag wins on **67%** of blocks. The attention viewer agrees: near the start of a poem, the last layer puts about 40% of its attention on the poet tag.

## The data

| | |
| :--- | :--- |
| Unique couplets | 38,154 |
| Poets | 42 (28 with enough data to appear in the demo) |
| Training characters | 2.35 million (about 2.3 times Tiny Shakespeare) |
| Validation characters | 265 thousand |
| Vocabulary | 56 characters |

Top poets by couplets: Allama Iqbal (12,143), Meer Taqi Meer (2,984), Mirza Ghalib (1,901), Riyaz Khairabadi (1,686), Nazeer Akbarabadi (1,603), Jaun Elia (1,461). Full list in `data/poets.json` after running `prepare.py`.

## The model

The decoder-only Transformer from the end of Karpathy's video:

```
idx (B, T)  ->  token embedding + positional embedding     (B, T, 384)
            ->  6 x Block:
                    x = x + MultiHeadAttention(LayerNorm(x))   6 heads of 64 channels, causal mask
                    x = x + FeedForward(LayerNorm(x))          384 -> 1536 -> 384, ReLU
            ->  LayerNorm -> lm_head                        (B, T, 56) logits
```

| Setting | `full` (Colab GPU) | `mac` (Apple M1) |
| :--- | :---: | :---: |
| Layers / heads / channels | 6 / 6 / 384 | 4 / 4 / 256 |
| Context length | 256 characters | 128 characters |
| Parameters | 10.8M | 3.2M |
| Dropout | 0.2 | 0.1 |

Training uses AdamW with linear warmup and cosine decay, gradient clipping, and float16 autocast on CUDA.

## Run it yourself

```bash
pip install -r requirements.txt
python data/prepare.py                 # download, clean, tokenize (about 15 seconds)
python train.py --preset tiny          # 2-minute check that everything works
python train.py --preset mac           # about 15 minutes on an Apple M1
python sample.py --poet Ghalib         # write some poetry
python sample.py --poet Iqbal --prompt "خودی کو کر بلند اتنا"
python eval_poets.py --ckpt out-mac/ckpt.pt
python app.py                          # Gradio demo, at http://127.0.0.1:7860
python export_web.py --ckpt out-mac/ckpt.pt && python -m http.server -d web   # browser demo, at http://127.0.0.1:8000
```

For the full model, open [`colab_train.ipynb`](https://colab.research.google.com/github/huzaifh02/shayar-gpt/blob/main/colab_train.ipynb) in Google Colab, select a **T4 GPU** runtime and run all cells. Checkpoints are saved to Google Drive, so a disconnect only costs you the steps since the last evaluation.

To publish the weights and the demo (needs a free Hugging Face account; the static Space is free):

```bash
python -c "from huggingface_hub import login; login()"
python publish_hf.py --ckpt out-full/ckpt.pt     # or out-mac/ckpt.pt
```

## Files

| File | What it does |
| :--- | :--- |
| `data/prepare.py` | Downloads both sources, normalizes Urdu text, merges poet names, deduplicates, formats couplets with poet tags, writes `train.bin`, `val.bin`, `meta.pkl` |
| `model.py` | The GPT: `Head`, `MultiHeadAttention`, `FeedForward`, `Block`, `GPT` |
| `train.py` | Training loop with presets, evaluation, checkpointing, resume, loss log and plot |
| `sample.py` | Generate couplets for a poet, optionally continuing your first line |
| `eval_poets.py` | Checks that the poet tag changes the model's predictions |
| `export.py` | Strips optimizer state to make a small checkpoint |
| `export_web.py` | Exports the model to ONNX (next-character logits and attention for the last position) and checks it against PyTorch |
| `web/` | The in-browser demo: `index.html`, `app.js`, and `shayar.js` (generation logic, mirrors `sample.py`) |
| `app.py` | The same demo as a local Gradio app |
| `publish_hf.py` | Uploads the weights and deploys the static demo Space in one command |
| `colab_train.ipynb` | Full training run on Google Colab's free GPU |

## Credits

- All poetry belongs to its poets and was collected by the [Rekhta Foundation](https://www.rekhta.org). Please support their work.
- Datasets: [amir9ume/urdu_ghazals_rekhta](https://github.com/amir9ume/urdu_ghazals_rekhta) (MIT) and [Khurram123/urdu-poetry-mega-corpus](https://huggingface.co/datasets/Khurram123/urdu-poetry-mega-corpus).
- Model and training code follow Andrej Karpathy's [Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY) and [nanoGPT](https://github.com/karpathy/nanoGPT).

This is an educational, non-commercial project. Generated verse is machine-made and often doesn't scan or make sense.
