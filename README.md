# Shayar-GPT · شاعر جی پی ٹی

**A GPT built and trained from scratch that writes Urdu ghazals in the style of Ghalib, Iqbal and Meer, and Persian verse in the style of Iqbal.**

No pretrained weights, no fine-tuning of someone else's model: the tokenizer, the Transformer and the training loop are plain PyTorch, following Andrej Karpathy's [*Let's build GPT: from scratch, in code, spelled out*](https://www.youtube.com/watch?v=kCc8FmEb1nY).

- **Live demo:** [huggingface.co/spaces/huzaifh02/shayar-gpt](https://huggingface.co/spaces/huzaifh02/shayar-gpt). The model runs entirely in your browser.
- **Model weights:** [huggingface.co/huzaifh02/shayar-gpt](https://huggingface.co/huzaifh02/shayar-gpt) (PyTorch and ONNX)

I trained four versions, from 3.2M parameters on a Mac to 10.9M on a Colab T4. The biggest lesson: **lower validation loss didn't mean better Urdu**. The model got better at predicting the tags I added. When I scored just the verse, the improvement disappeared.

## What it does

- **Writes as a chosen poet.** Every couplet in the training data is preceded by a tag such as `<غالب|ur>`. At generation time the tag of the poet you pick is inserted before each couplet, and the model writes in that voice.
- **Signs where a poet signs.** The last couplet of a ghazal (the maqta) carries the poet's pen name (takhallus). Complete ghazals in the training data mark it with `<غالب|ur|مقطع>`, so the model learns to put the signature there.
- **Learns repeated endings.** The model reads 512 characters of context (about six couplets). It often repeats the last word, but doesn't always maintain the full refrain (radif).
- **Urdu or Persian, on request.** A language tag (`ur`/`fa`) lets you ask for Iqbal in either language.
- **Shows what it looks at.** For any character of a poem, the demo shows how much attention it paid to every earlier character, including the tag lines.
- **Runs in the browser.** The model is exported to ONNX and runs with ONNX Runtime Web; the demo is a static page with no server.

## Sample output

From the final model (v3), temperature 0.8, unedited. Only the last couplet of each poem is shown:

**Mirza Ghalib**, last couplet of a 5-couplet ghazal, signed in the maqta:
```
خاک جا کے ہم نے لیا ہے پھر آپ کا غالبؔ
ہنوز کرتے ہیں کس کی روداد زلف بالی
```

**Meer Taqi Meer**, maqta of a 3-couplet ghazal:
```
اس کے ہوتے جاری ہے کہ برق حیات
تم کو میرؔ سے نہ ملا منہ پر
```

**Allama Iqbal, in Persian** (`--lang fa`):
```
ہر کہ از رحم می سوز و ساز باش
از شرابی نیازی با امیاز باش
```

**Allama Iqbal, in Urdu:**
```
عالم استعار ہیں اپنے خوابوں میں کس شمع کی ہے فال
آباد ہیں اب اسی انداز ہستی میری خاکستر کا
```

The model picks up poetic vocabulary and imagery, but the grammar, meter and meaning are often off.

## Results across versions

I compared versions using [`eval_poets.py`](eval_poets.py) (500 held-out poems) and [`metrics.py`](metrics.py) (100 generated 5-couplet poems per version, compared with held-out poetry). Signature placement and identity are measured only among poems with a marked signature. The Iqbal language check uses a heuristic on 10 poems per language.

| Version | What changed |
| :--- | :--- |
| `mac` | Karpathy's model at 3.2M parameters, trained on an Apple M1 (38K couplets) |
| v1 | Full size: 10.8M parameters on a Colab T4 (same 38K couplets) |
| v2 | More data: a third Rekhta source, 103K couplets |
| **v3** | **Data format:** a tag before every couplet, a language tag, whole ghazals with the maqta marked; context 256 → 512 |

| Metric | `mac` | v1 | v2 | **v3** | Real poetry |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Correct poet tag gives lower loss | 67% | 84% | 86% | **94%** | – |
| ...for poets with fewer than 1,000 couplets | – | – | 78% | **89%** | – |
| Radif consistency (second misras ending in the same word) | 30% | 45% | 43% | **84%** | 70% |
| Poems with a takhallus (signature) | 32% | 24% | 22% | **56%** | 37% |
| ...takhallus only in the last couplet | 28% | 17% | 9% | **70%** | 54% |
| ...takhallus names the right poet | 12% | 17% | 45% | **79%** | 95% |
| Iqbal asked for Persian → Persian | – | – | – | **100%** | – |
| Iqbal asked for Urdu → Persian | – | – | – | **0%** | – |
| Word 6-grams copied from training | 0% | 0% | 0% | 0% | 1.5% |
| Whole lines copied from training | 0% | 0% | 0% | 0% | 1.2% |
| Validation loss on verse characters | 1.63 | 1.47 | 1.43 | 1.44 | – |

What this shows:
- **More data (v1 → v2) improved style:** the signature named the right poet far more often (17% → 45%).
- **The data format (v2 → v3) improved form:** the signature moved into the last couplet (9% → 70%), the refrain held (43% → 84%), and the poet tag worked better, most of all for poets with little data (78% → 89%).
- **Verse loss barely moved from v2 to v3** (1.43 vs 1.44). This measures next-character prediction, not grammatical correctness.
- **Overlap was low.** Six-word and whole-line matches with the training set rounded to 0.0% on these samples. This doesn't rule out memorization.
- **Caveat:** radif consistency is above real poetry, which suggests the model repeats line endings more rigidly than poets do. The metric doesn't yet check that the rhyming word before the refrain (qafia) changes.

Two sampling rules apply to every version: poems always get the requested number of couplets, and a word may not repeat three times in a row. That second rule took loops like `باک باک باک` from 5% of poems to 0%; a usual repetition penalty would instead punish common letters and the refrain in a character-level model.

## Problems along the way

| Problem | What I did |
| :--- | :--- |
| The 10.8M model trained at 4.5 s/step on an Apple M1 (about 6 hours per run) | Trained on a free Colab T4 instead, with checkpoints in Google Drive. One run disconnected at step 4,251 and resumed from there. |
| I wanted a demo without a running inference server | Exported the model to ONNX and ran it in the browser with ONNX Runtime Web, on a free static Space |
| Some poems stopped after one line | Generation may not end a poem before the requested number of couplets |
| Word loops (`باک باک باک`); a standard repetition penalty would punish common letters and the refrain in a character model | Blocked only a word's third consecutive repeat: loops 5% → 0% |
| The signature (takhallus) landed in random couplets, because training cut ghazals into 5-couplet chunks | Kept ghazals whole and tagged the final couplet: in the last couplet 9% → 70% |
| Iqbal drifted into Persian unprompted | Detected the language per block and added a language tag: Persian only when asked |
| Validation loss improved from 1.32 to 1.12 in v3, which looked like a big win | Scored verse characters only: the gain disappeared when I excluded the easy-to-predict tags. |

## The bottleneck

The model's style and form improved with every version, but its grammar stopped improving at v2. The limit is data, not the code. A common rule of thumb for language models is about 20 training tokens per parameter. This model has 10.9M parameters and 7.4M training characters: **less than one unique token per parameter** (training saw about 164M characters, roughly 22 passes over the same poems). There isn't enough Urdu poetry to learn the language from, so the model learns vocabulary, imagery and form instead. Karpathy's same-size model on Shakespeare hits the same kind of wall (validation loss 1.47 on English, so not directly comparable), and his suggestion there is to fine-tune a pretrained GPT-2.

Fixing grammar while keeping the project from scratch would take two things: pretraining on a large general Urdu corpus before the poetry, and a subword (BPE) tokenizer so that words, not single characters, become the units the model learns.

## The data

| | |
| :--- | :--- |
| Unique couplets | 103,511 |
| Complete ghazals | 11,138 (the rest are couplets without ghazal boundaries) |
| Poets | 61 named poets plus one shared tag for about 900 others |
| Persian | 6,960 couplets, all Iqbal's |
| Training characters | 7.4 million, including the tag lines |
| Vocabulary | 64 characters |

All poetry is used for training, because the large "other poets" group (59,629 couplets) is where the model learns most of its Urdu. The demo only offers the three poets with the most data: Allama Iqbal (12,160 couplets), Meer Taqi Meer (2,985) and Mirza Ghalib (1,901).

## The model

The decoder-only Transformer from the end of Karpathy's video:

```
idx (B, T)  ->  token embedding + positional embedding     (B, T, 384)
            ->  6 x Block:
                    x = x + MultiHeadAttention(LayerNorm(x))   6 heads of 64 channels, causal mask
                    x = x + FeedForward(LayerNorm(x))          384 -> 1536 -> 384, ReLU
            ->  LayerNorm -> lm_head                        (B, T, 64) logits
```

v3: 6 layers, 6 heads, 384 channels, 512-character context, dropout 0.2, 10.9M parameters. Trained for 10,000 steps (batch 32 × 512) on a free Colab T4, with AdamW, warmup and cosine decay, gradient clipping and float16 autocast.

The [v3 training curve](https://huggingface.co/huzaifh02/shayar-gpt/blob/main/loss.png) includes tag characters. The published checkpoint is from step 9,700 (best validation loss 1.1219), not the final step.

## Inference: KV cache

Without a cache, every new character reruns the model over the whole context (up to 512 characters). With the cache, the keys and values of earlier characters are kept, and each step runs only the new character, so its query attends to the cached keys. Queries are never cached. The browser downloads a single ONNX graph that handles both cases: it takes the cache as an input (`past`, which may be empty) and returns the extended one (`present`). When a poem outgrows the 512-character window, the cache is rebuilt from the last 256 characters, because positions are absolute within the window.

Three fixed-seed poems matched byte for byte with and without caching in both `export_web.py` (PyTorch) and `web/bench.mjs` (the browser's `shayar.js`). The export also checks logits at positions 1, 50, 300 and 511 against a tolerance of 1e-4. Beyond 512 characters, cached and uncached text can diverge: the uncached path slides a full window while the cache restarts with half a window.

Time for one next-character prediction on an Apple M1 CPU, 20-run averages after warmup. These calls request logits only, excluding prompt prefill and returning the updated cache to the caller. They measure a single step, not end-to-end browser speed.

| Context | Uncached | Cached | Speed-up |
| :---: | ---: | ---: | :---: |
| 64 | 22.1 ms | 4.3 ms | 5.1x |
| 256 | 77.4 ms | 6.0 ms | 13.0x |
| 512 | 168.6 ms | 7.6 ms | 22.3x |

(onnxruntime 1.32 in Python, `bench.py`. Through `shayar.js` on onnxruntime-node: 4.1x, 10.4x and 16.2x.) A whole 3-couplet poem in `shayar.js` took 1.0–2.2 s cached against 4.6–10.7 s uncached.

A full cache is n_layer × 2 × block_size × n_embd × 4 bytes = 6 × 2 × 512 × 384 × 4 = 9,437,184 bytes (9.0 MiB).

## My contribution

The model architecture and training loop follow Karpathy's lecture. Everything around them was designed, built and measured in this project:
- **Data pipeline:** merging three Rekhta-derived sources, Urdu text normalization, poet-name reconciliation, deduplication, Urdu/Persian detection.
- **Conditioning format:** per-couplet poet and language tags and the maqta mark, with generation code that inserts them.
- **Evaluation:** poet-tag win rate, radif consistency, takhallus placement, language control and memorization checks, run on every version.
- **Sampling fixes:** guaranteed couplet count and the word-loop block.
- **Deployment:** ONNX export checked against PyTorch, the in-browser demo with the attention viewer, and one-command publishing to Hugging Face.

## Run it yourself

```bash
pip install -r requirements.txt
python data/prepare.py                 # download, clean, tokenize
python train.py --preset tiny          # 2-minute check that everything works
python sample.py --poet Ghalib --couplets 5
python sample.py --poet Iqbal --lang fa
python eval_poets.py --ckpt out-full/ckpt.pt
python metrics.py --ckpt out-full/ckpt.pt
python app.py                          # local demo, at http://127.0.0.1:7860
```

For the full model, open [`colab_train.ipynb`](https://colab.research.google.com/github/huzaifh02/shayar-gpt/blob/main/colab_train.ipynb) in Google Colab and select a **T4 GPU** runtime. The notebook saves to `MyDrive/shayar-gpt/out-full-v3/`. Use `last.pt` to resume training and `ckpt.pt` for inference. The local examples assume you copied the best checkpoint into `out-full/`; if you kept the folder as `out-gdrive-v3/`, pass `--ckpt out-gdrive-v3/ckpt.pt` instead.

To publish the weights and the browser demo (needs a free Hugging Face account):

```bash
python -c "from huggingface_hub import login; login()"
python publish_hf.py --ckpt out-full/ckpt.pt
```

## Files

| File | What it does |
| :--- | :--- |
| `data/prepare.py` | Downloads the sources, normalizes, deduplicates, tags couplets with poet and language, marks the maqta, writes `train.bin`, `val.bin`, `meta.pkl` |
| `model.py` | The GPT: `Head`, `MultiHeadAttention`, `FeedForward`, `Block`, `GPT` |
| `train.py` | Training loop with presets, evaluation, checkpointing, resume, loss log and plot |
| `sample.py` | Generates couplets for a poet and language, inserting the tag lines |
| `eval_poets.py` | Checks that the poet tag changes the model's predictions |
| `metrics.py` | Radif, takhallus placement, language control and copying, next to real poetry |
| `export.py` | Strips optimizer state to make a small checkpoint |
| `export_web.py` | Exports the model to ONNX (with KV-cache inputs) and checks it against PyTorch |
| `bench.py` | Times one generation step with and without the KV cache (onnxruntime, CPU) |
| `web/` | The in-browser demo (`shayar.js` mirrors `sample.py`); `bench.mjs` checks and benchmarks it under Node.js |
| `app.py` | The same demo as a local Gradio app |
| `publish_hf.py` | Uploads the weights and deploys the static demo Space |
| `colab_train.ipynb` | Full training run on Google Colab's free GPU |

## Credits

- All poetry belongs to its poets and was collected by the [Rekhta Foundation](https://www.rekhta.org). Please support their work.
- Datasets: [amir9ume/urdu_ghazals_rekhta](https://github.com/amir9ume/urdu_ghazals_rekhta) (MIT), [Khurram123/urdu-poetry-mega-corpus](https://huggingface.co/datasets/Khurram123/urdu-poetry-mega-corpus) and [Pranjalya/ghazals-nazms-shers-rekhta](https://huggingface.co/datasets/Pranjalya/ghazals-nazms-shers-rekhta) (MIT).
- Model and training code follow Andrej Karpathy's [Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY) and [nanoGPT](https://github.com/karpathy/nanoGPT).

This is an educational, non-commercial project. Generated verse is machine-made and often doesn't scan or make sense.
