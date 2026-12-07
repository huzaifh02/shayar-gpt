"""
Build the Shayar-GPT training data.

Sources (all trace back to Rekhta, https://www.rekhta.org):
  1. Hugging Face dataset Khurram123/urdu-poetry-mega-corpus (couplets with poet names)
  2. GitHub amir9ume/urdu_ghazals_rekhta (full ghazals, MIT license)
  3. Hugging Face dataset Pranjalya/ghazals-nazms-shers-rekhta (full ghazals of ~950 poets, MIT license).
     Poets without their own entry in POETS share the generic tag <شاعر>.

Output (next to this file):
  train.bin, val.bin  token ids as uint16
  meta.pkl            vocab (stoi, itos) and poet list

Every couplet is preceded by a tag line with the poet and the language (ur or fa), and the last
couplet of a complete ghazal is marked as the maqta (where poets put their takhallus):

    <غالب|ur>
    first misra of couplet 1
    second misra of couplet 1
    <غالب|ur>
    ...
    <غالب|ur|مقطع>
    first misra of the last couplet
    second misra of the last couplet

Ghazals from the two full-ghazal sources stay whole (one block each); the Hugging Face couplet
list has no ghazal boundaries, so it is cut into blocks of COUPLETS_PER_BLOCK without a maqta mark.
Blocks are separated by a blank line.

Run:  python data/prepare.py
"""

import json
import os
import pickle
import random
import re
import subprocess
import unicodedata
import zipfile
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")
REKHTA_REPO = "https://github.com/amir9ume/urdu_ghazals_rekhta.git"
HF_DATASET = "Khurram123/urdu-poetry-mega-corpus"
PRANJALYA_DATASET = "Pranjalya/ghazals-nazms-shers-rekhta"
PRANJALYA_FILES = ["rekhta_top_poets_ghazals.json", "rekhta_all_poets_ghazals.json"]

FORMAT = 2                 # 1: one <poet> tag per block; 2: <poet|lang> before every couplet, maqta marked
COUPLETS_PER_BLOCK = 5     # for the Hugging Face couplet list, which has no ghazal boundaries
MAX_GHAZAL_COUPLETS = 15   # longer poems are split; only their final part gets the maqta mark
MAQTA = "مقطع"
MIN_CHAR_COUNT = 30        # couplets containing rarer characters are dropped as noise
MIN_POET_COUPLETS = 300    # poets with fewer couplets are still trained on, but not offered in the demo
SEED = 1337

# canonical poet id -> (Urdu tag used in the text, English display name)
POETS = {
    "ghalib": ("غالب", "Mirza Ghalib"),
    "iqbal": ("اقبال", "Allama Iqbal"),
    "faiz": ("فیض", "Faiz Ahmad Faiz"),
    "meer": ("میر", "Meer Taqi Meer"),
    "jaun": ("جون ایلیا", "Jaun Elia"),
    "faraz": ("فراز", "Ahmad Faraz"),
    "parveen": ("پروین شاکر", "Parveen Shakir"),
    "riaz": ("ریاض خیرآبادی", "Riyaz Khairabadi"),
    "nazeer": ("نظیر اکبرآبادی", "Nazeer Akbarabadi"),
    "aatish": ("آتش", "Haidar Ali Aatish"),
    "zafar_iqbal": ("ظفر اقبال", "Zafar Iqbal"),
    "firaq": ("فراق", "Firaq Gorakhpuri"),
    "siraj": ("سراج", "Siraj Aurangabadi"),
    "akbar": ("اکبر الہ آبادی", "Akbar Allahabadi"),
    "qateel": ("قتیل شفائی", "Qateel Shifai"),
    "momin": ("مومن", "Momin Khan Momin"),
    "hasrat": ("حسرت موہانی", "Hasrat Mohani"),
    "munir": ("منیر نیازی", "Munir Niazi"),
    "ameer_minai": ("امیر مینائی", "Ameer Minai"),
    "nida": ("ندا فاضلی", "Nida Fazli"),
    "bahadur_shah": ("بہادر شاہ ظفر", "Bahadur Shah Zafar"),
    "rahat": ("راحت اندوری", "Rahat Indori"),
    "ada": ("ادا جعفری", "Ada Jafri"),
    "dagh": ("داغ", "Dagh Dehlvi"),
    "habib": ("حبیب جالب", "Habib Jalib"),
    "javed": ("جاوید اختر", "Javed Akhtar"),
    "jigar": ("جگر", "Jigar Moradabadi"),
    "sahir": ("ساحر", "Sahir Ludhianvi"),
    "waseem": ("وسیم بریلوی", "Waseem Barelvi"),
    "mohsin": ("محسن نقوی", "Mohsin Naqvi"),
    "jaan_nisar": ("جاں نثار اختر", "Jaan Nisar Akhtar"),
    "wali": ("ولی", "Wali Mohammad Wali"),
    "gulzar": ("گلزار", "Gulzar"),
    "hali": ("حالی", "Altaf Hussain Hali"),
    "tabatabai": ("طباطبائی", "Nazm Tabatabai"),
    "naseer": ("نصیر ترابی", "Naseer Turabi"),
    "kaifi": ("کیفی اعظمی", "Kaifi Azmi"),
    "naji": ("ناجی", "Naji Shakir"),
    "anees": ("انیس", "Meer Anees"),
    "fahmida": ("فہمیدہ ریاض", "Fahmida Riaz"),
    "rashid": ("ن م راشد", "Noon Meem Rashid"),
    "khusrau": ("خسرو", "Ameer Khusrau"),
    "shad": ("شاد عظیم آبادی", "Shad Azimabadi"),
    "sauda": ("سودا", "Mohammad Rafi Sauda"),
    "nasir": ("ناصر کاظمی", "Nasir Kazmi"),
    "qasmi": ("احمد ندیم قاسمی", "Ahmad Nadeem Qasmi"),
    "saleem_kausar": ("سلیم کوثر", "Saleem Kausar"),
    "sardar_jafri": ("علی سردار جعفری", "Ali Sardar Jafri"),
    "shakeel": ("شکیل بدایونی", "Shakeel Badayuni"),
    "majrooh": ("مجروح سلطانپوری", "Majrooh Sultanpuri"),
    "pirzada": ("پیرزادہ قاسم", "Pirzada Qasim"),
    "munawwar": ("منور رانا", "Munawwar Rana"),
    "aitbar": ("اعتبار ساجد", "Aitbar Sajid"),
    "majaz": ("مجاز", "Asrar ul Haq Majaz"),
    "mushtaq": ("احمد مشتاق", "Ahmad Mushtaq"),
    "adil": ("عادل منصوری", "Adil Mansuri"),
    "shahryar": ("شہریار", "Shahryar"),
    "tahzeeb": ("تہذیب حافی", "Tahzeeb Hafi"),
    "khumar": ("خمار بارہ بنکوی", "Khumar Barabankavi"),
    "bashar": ("بشر نواز", "Bashar Nawaz"),
    "akhtarul_iman": ("اختر الایمان", "Akhtar ul Iman"),
    "other": ("شاعر", "Other poets"),
}
GENERIC_POET = "other"

# poet names as they appear in the Hugging Face corpus (after normalize()) -> poet id
HF_NAMES = {
    "Allama Iqbal": "iqbal", "علامہ اقبال": "iqbal",
    "Meer Taqi Meer": "meer", "میر تقی میر": "meer",
    "Mirza Ghalib": "ghalib", "مرزا غالب": "ghalib",
    "ریاضؔ خیرآبادی": "riaz", "ریاض خیرآبادی": "riaz",
    "نظیر اکبر آبادی": "nazeer",
    "Jaun Eliya": "jaun", "جون ایلیا": "jaun",
    "حیدر علی آتش": "aatish",
    "ظفر اقبال": "zafar_iqbal",
    "Faraq Ghork Pori": "firaq",
    "Ahmad Faraz": "faraz", "احمد فراز": "faraz",
    "سراج اورنگ آبادی": "siraj",
    "Akbar Allah Abadi": "akbar",
    "قتیل شفائی": "qateel",
    "Momin Khan Momin": "momin",
    "Perveen Shakir": "parveen", "پروین شاکر": "parveen",
    "Hasrat Mohani": "hasrat",
    "منیر نیازی": "munir",
    "Faiz Ahamd Faiz": "faiz", "فیض احمد فیض": "faiz",
    "Ameer Menai": "ameer_minai",
    "ندا فاضلی": "nida",
    "Bahadur Shah Zafar": "bahadur_shah",
    "Rahat Indori": "rahat",
    "Ada Jafri": "ada",
}

# folder names in the Rekhta repo -> poet id
REKHTA_NAMES = {
    "ahmad-faraz": "faraz", "akbar-allahabadi": "akbar", "allama-iqbal": "iqbal",
    "altaf-hussain-hali": "hali", "ameer-khusrau": "khusrau", "bahadur-shah-zafar": "bahadur_shah",
    "dagh-dehlvi": "dagh", "fahmida-riaz": "fahmida", "faiz-ahmad-faiz": "faiz",
    "firaq-gorakhpuri": "firaq", "gulzar": "gulzar", "habib-jalib": "habib",
    "jaan-nisar-akhtar": "jaan_nisar", "jaun-eliya": "jaun", "javed-akhtar": "javed",
    "jigar-moradabadi": "jigar", "kaifi-azmi": "kaifi", "meer-anees": "anees",
    "meer-taqi-meer": "meer", "mirza-ghalib": "ghalib", "mohsin-naqvi": "mohsin",
    "naji-shakir": "naji", "naseer-turabi": "naseer", "nazm-tabatabai": "tabatabai",
    "nida-fazli": "nida", "noon-meem-rashid": "rashid", "parveen-shakir": "parveen",
    "sahir-ludhianvi": "sahir", "wali-mohammad-wali": "wali", "waseem-barelvi": "waseem",
}

# poet page slugs in the Pranjalya dump -> poet id (anyone else gets GENERIC_POET)
PRANJALYA_NAMES = {
    **REKHTA_NAMES,
    "zafar-iqbal": "zafar_iqbal", "ameer-minai": "ameer_minai", "hasrat-mohani": "hasrat",
    "qateel-shifai": "qateel", "muneer-niyazi": "munir", "momin-khan-momin": "momin",
    "rahat-indori": "rahat", "shad-azimabadi": "shad", "mohammad-rafi-sauda": "sauda",
    "nasir-kazmi": "nasir", "ahmad-nadeem-qasmi": "qasmi", "saleem-kausar": "saleem_kausar",
    "ali-sardar-jafri": "sardar_jafri", "shakeel-badayuni-3": "shakeel", "majrooh-sultanpuri": "majrooh",
    "pirzada-qasim": "pirzada", "munawwar-rana": "munawwar", "aitbar-sajid": "aitbar",
    "asrarul-haq-majaz": "majaz", "ahmad-mushtaq": "mushtaq", "adil-mansuri": "adil",
    "shahryar": "shahryar", "tahzeeb-hafi": "tahzeeb", "khumar-barabankavi": "khumar",
    "bashar-nawaz": "bashar", "akhtarul-iman": "akhtarul_iman",
}

# Arabic code points that look identical to Urdu letters but are different characters
CHAR_MAP = {
    "ي": "ی", "ى": "ی", "ك": "ک", "ه": "ہ", "ۀ": "ۂ", "ة": "ۃ",
    "?": "؟", ",": "،", ";": "؛", "٫": "،",
    "\u00a0": " ", "\u200b": "", "\u200c": "", "\u200d": "", "\u200e": "", "\u200f": "", "\ufeff": "",
    "\u0640": "",  # tatweel (letter stretching)
}
# harakat (short-vowel marks) and other optional diacritics
DIACRITICS = re.compile("[\u064b-\u0652\u0655-\u065f\u0670\u06d6-\u06ed]")
ALLOWED = re.compile(r"[^\u0600-\u06ff \n!'\"()\-]")


def normalize(s):
    s = unicodedata.normalize("NFC", s)
    s = "".join(CHAR_MAP.get(c, c) for c in s)
    s = unicodedata.normalize("NFC", s)
    s = DIACRITICS.sub("", s)
    s = ALLOWED.sub("", s)
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()


URDU_ONLY_LETTERS = set("ٹڈڑںےۓ")
URDU_WORDS = {"ہے", "ہیں", "میں", "کی", "کا", "کے", "کو", "نے", "سے", "نہیں", "تھا", "تھی", "تھے", "ہوں", "یہ", "وہ"}
PERSIAN_WORDS = {"است", "را", "می", "از", "نیست", "ہست", "چون", "چو", "ز", "بر", "ما", "شد", "کرد", "باشد"}


def is_persian(lines):
    """Persian vs Urdu from Urdu-only letters and common function words of each language."""
    words = [w.replace("ؔ", "") for l in lines for w in l.split()]
    urdu = sum(c in URDU_ONLY_LETTERS for l in lines for c in l) + sum(w in URDU_WORDS for w in words)
    persian = sum(w in PERSIAN_WORDS for w in words)
    return persian > urdu


def tag_line(tag, lang, maqta=False):
    return f"<{tag}|{lang}|{MAQTA}>" if maqta else f"<{tag}|{lang}>"


def normalize_name(s):
    s = unicodedata.normalize("NFC", s)
    s = "".join(CHAR_MAP.get(c, c) for c in s)
    return re.sub(r"\s+", " ", s).strip()


def download():
    os.makedirs(RAW, exist_ok=True)
    repo = os.path.join(RAW, "urdu_ghazals_rekhta")
    if not os.path.isdir(repo):
        subprocess.run(["git", "clone", "-q", "--depth", "1", REKHTA_REPO, repo], check=True)
    extracted = os.path.join(repo, "dataset", "dataset")
    if not os.path.isdir(extracted):
        with zipfile.ZipFile(os.path.join(repo, "dataset", "dataset.zip")) as z:
            z.extractall(os.path.join(repo, "dataset"))
    return extracted


def load_hf():
    """Couplets from the Hugging Face corpus, kept in dataset order (consecutive rows are usually one ghazal)."""
    from datasets import load_dataset
    ds = load_dataset(HF_DATASET, split="train", cache_dir=os.path.join(RAW, "hf"))
    ghazals, current, current_poet = [], [], None
    unknown = Counter()
    for row in ds:
        name = normalize_name(row["poet"] or "")
        poet = HF_NAMES.get(name)
        if poet is None:
            unknown[name] += 1
            continue
        couplet = (normalize(row["misra1"] or ""), normalize(row["misra2"] or ""))
        if poet != current_poet and current:
            ghazals.append((current_poet, current))
            current = []
        current_poet = poet
        current.append(couplet)
    if current:
        ghazals.append((current_poet, current))
    if unknown:
        print("  skipped unknown poet names in HF corpus:", dict(unknown))
    return ghazals


def load_rekhta(root):
    """One ghazal per file; lines alternate first misra / second misra."""
    ghazals = []
    for folder in sorted(os.listdir(root)):
        poet = REKHTA_NAMES.get(folder)
        ur = os.path.join(root, folder, "ur")
        if poet is None or not os.path.isdir(ur):
            continue
        for fname in sorted(os.listdir(ur)):
            with open(os.path.join(ur, fname), encoding="utf-8") as f:
                lines = [normalize(l) for l in f]
            lines = [l for l in lines if l]
            couplets = [(lines[i], lines[i + 1]) for i in range(0, len(lines) - 1, 2)]
            if couplets:
                ghazals.append((poet, couplets))
    return ghazals


def load_pranjalya():
    """Full ghazals keyed by poet page URL; couplets are separated by blank lines."""
    from huggingface_hub import hf_hub_download
    ghazals, poems_seen = [], set()
    for fname in PRANJALYA_FILES:
        path = hf_hub_download(PRANJALYA_DATASET, fname, repo_type="dataset", cache_dir=os.path.join(RAW, "hf"))
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        for poet_url, poems in data.items():
            poet = PRANJALYA_NAMES.get(poet_url.rstrip("/").split("/")[-1], GENERIC_POET)
            for poem_url, poem in (poems or {}).items():
                if poem_url in poems_seen or not poem.get("ur"):
                    continue
                poems_seen.add(poem_url)
                couplets = []
                for stanza in re.split(r"\n\s*\n", poem["ur"]):
                    lines = [l for l in (normalize(l) for l in stanza.split("\n")) if l]
                    couplets += [(lines[i], lines[i + 1]) for i in range(0, len(lines) - 1, 2)]
                if couplets:
                    ghazals.append((poet, couplets))
    return ghazals


def couplet_key(c):
    return re.sub(r"\s+", "", c[0] + c[1])


def main():
    rekhta_root = download()

    print("loading sources...")
    sources = {"rekhta": load_rekhta(rekhta_root), "pranjalya": load_pranjalya(), "hf": load_hf()}
    for name, ghazals in sources.items():
        print(f"  {name}: {len(ghazals)} ghazal runs, {sum(len(c) for _, c in ghazals)} couplets")

    # full-ghazal sources first so they win when the same couplet also appears in the HF couplet list
    tagged = ([(p, cs, True) for p, cs in sources["rekhta"] + sources["pranjalya"]]
              + [(p, cs, False) for p, cs in sources["hf"]])
    seen, ghazals = set(), []
    dropped_dupes = dropped_short = 0
    for poet, couplets, whole in tagged:
        kept = []
        for c in couplets:
            if len(c[0]) < 8 or len(c[1]) < 8:
                dropped_short += 1
                continue
            key = couplet_key(c)
            if key in seen:
                dropped_dupes += 1
                continue
            seen.add(key)
            kept.append(c)
        if kept:
            ghazals.append((poet, kept, whole))
    print(f"  dropped {dropped_dupes} duplicate and {dropped_short} too-short couplets")

    counts = Counter()
    for _, couplets, _ in ghazals:
        for a, b in couplets:
            counts.update(a + "\n" + b)
    rare = {ch for ch, n in counts.items() if n < MIN_CHAR_COUNT}
    if rare:
        before = sum(len(c) for _, c, _ in ghazals)
        ghazals = [(p, [c for c in cs if not (set(c[0] + c[1]) & rare)], w) for p, cs, w in ghazals]
        ghazals = [(p, cs, w) for p, cs, w in ghazals if cs]
        after = sum(len(c) for _, c, _ in ghazals)
        print(f"  dropped {before - after} couplets containing rare characters: {sorted(rare)}")

    blocks = []
    lang_couplets = Counter()
    for poet, couplets, whole in ghazals:
        tag = POETS[poet][0]
        size = MAX_GHAZAL_COUPLETS if whole else COUPLETS_PER_BLOCK
        for start in range(0, len(couplets), size):
            part = couplets[start:start + size]
            # per block: the HF source is one long run per poet, mixing Urdu and Persian poems
            lang = "fa" if is_persian([l for c in part for l in c]) else "ur"
            lang_couplets[(poet, lang)] += len(part)
            has_maqta = whole and start + size >= len(couplets)
            lines = []
            for j, (a, b) in enumerate(part):
                lines += [tag_line(tag, lang, maqta=has_maqta and j == len(part) - 1), a, b]
            blocks.append((poet, "\n".join(lines) + "\n\n"))

    random.Random(SEED).shuffle(blocks)
    n_val = len(blocks) // 10
    val_text = "".join(text for _, text in blocks[:n_val])
    train_text = "".join(text for _, text in blocks[n_val:])

    chars = sorted(set(train_text + val_text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    np.array([stoi[c] for c in train_text], dtype=np.uint16).tofile(os.path.join(HERE, "train.bin"))
    np.array([stoi[c] for c in val_text], dtype=np.uint16).tofile(os.path.join(HERE, "val.bin"))

    couplets_per_poet = Counter()
    for poet, couplets, _ in ghazals:
        couplets_per_poet[poet] += len(couplets)
    poets = [
        {"id": p, "tag": POETS[p][0], "name": POETS[p][1], "couplets": n,
         "persian_couplets": lang_couplets[(p, "fa")],
         "in_demo": n >= MIN_POET_COUPLETS and p != GENERIC_POET}
        for p, n in couplets_per_poet.most_common()
    ]
    meta = {"vocab_size": len(chars), "stoi": stoi, "itos": itos, "poets": poets, "format": FORMAT}
    with open(os.path.join(HERE, "meta.pkl"), "wb") as f:
        pickle.dump(meta, f)
    with open(os.path.join(HERE, "poets.json"), "w", encoding="utf-8") as f:
        json.dump(poets, f, ensure_ascii=False, indent=1)

    total = sum(couplets_per_poet.values())
    n_whole = sum(1 for _, _, w in ghazals if w)
    n_fa = sum(n for (_, lang), n in lang_couplets.items() if lang == "fa")
    print(f"\ncouplets: {total}   blocks: {len(blocks)}   poets: {len(poets)}   whole ghazals: {n_whole}")
    print(f"Persian couplets: {n_fa} ({n_fa / total * 100:.1f}%)")
    print(f"characters: train {len(train_text):,}   val {len(val_text):,}")
    print(f"vocab_size: {len(chars)}")
    print("vocabulary:", "".join(c if c != "\n" else "⏎" for c in chars))
    print("\ncouplets per poet:")
    for p in poets:
        fa = f"  ({p['persian_couplets']} Persian)" if p["persian_couplets"] else ""
        print(f"  {p['name']:22} {p['tag']:>15}  {p['couplets']:6}{fa}{'' if p['in_demo'] else '   (not in demo)'}")
    print("\nsample block:\n" + blocks[0][1])


if __name__ == "__main__":
    main()
