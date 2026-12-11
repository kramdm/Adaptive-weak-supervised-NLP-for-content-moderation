"""Download public datasets via HuggingFace `datasets` and save them as CSV
in modbot's format (columns: text, label[, chat_id]) under data/.

    pip install datasets
    python scripts/export_datasets.py            # Russian toxicity only
    python scripts/export_datasets.py --spam-en  # + English spam/ham (only for a sanity check)
    python scripts/export_datasets.py --spam-ru --no-hf
                                                 # only real Russian Telegram spam (alt-gnome)
    python scripts/export_datasets.py --kaggle-zip data/raw/archive.zip --no-hf
                                                 # Kaggle "Russian Language Toxic Comments" (2ch + Pikabu)

Labels: toxic -> "rude", spam -> "spam", everything else -> "ok".
"""

import argparse
import csv
import io
import zipfile
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data"


def write(rows, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["text", "label"])
        for text, label in rows:
            if text and text.strip():
                w.writerow([text.strip(), label])
                n += 1
    print(f"{path}: {n} rows")


def kaggle_2ch_pikabu(zip_path: str) -> None:
    # blackmoon/russian-language-toxic-comments: labeled.csv with columns comment, toxic (0.0 / 1.0)
    with zipfile.ZipFile(zip_path) as z:
        name = next(n for n in z.namelist() if n.endswith(".csv"))
        reader = csv.DictReader(io.TextIOWrapper(z.open(name), encoding="utf-8"))
        write(((r["comment"], "rude" if float(r["toxic"]) >= 0.5 else "ok") for r in reader),
              OUT / "toxic_2ch_pikabu.csv")


def toxic_okru() -> None:
    from datasets import load_dataset

    # AlexSham/Toxic_Russian_Comments: columns text, label (0 = normal, 1 = toxic), comments from ok.ru
    ds = load_dataset("AlexSham/Toxic_Russian_Comments")
    for split in ds:
        write(((r["text"], "rude" if int(r["label"]) == 1 else "ok") for r in ds[split]),
              OUT / f"toxic_okru_{split}.csv")


def spam_en() -> None:
    from datasets import load_dataset

    # thehamkercat/telegram-spam-ham: columns text_type (spam/ham), text; the texts are English
    ds = load_dataset("thehamkercat/telegram-spam-ham")
    for split in ds:
        write(((r["text"], "spam" if r["text_type"] == "spam" else "ok") for r in ds[split]),
              OUT / f"spam_en_{split}.csv")


def _is_spam(value) -> bool:
    if isinstance(value, str):
        v = value.strip().lower()
        return v in {"1", "spam", "true", "yes"}
    return bool(int(value))


def spam_ru(name: str) -> None:
    from datasets import load_dataset

    # alt-gnome/telegram-spam-20251030: Russian Telegram group messages, columns text, label
    # (0 = not spam, 1 = spam). The column names are checked, not assumed.
    ds = load_dataset(name)
    for split in ds:
        cols = ds[split].column_names
        text_col = "text" if "text" in cols else next(c for c in cols if "text" in c.lower() or "message" in c.lower())
        label_col = next(c for c in ("label", "is_spam", "spam", "class", "labels") if c in cols)
        out = OUT / f"spam_tg_{split}.csv"
        write(((r[text_col], "spam" if _is_spam(r[label_col]) else "ok") for r in ds[split]), out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--spam-en", action="store_true")
    ap.add_argument("--kaggle-zip", help="path to the Kaggle archive.zip with labeled.csv")
    ap.add_argument("--no-hf", action="store_true", help="skip the HuggingFace toxicity dataset")
    ap.add_argument("--spam-ru", action="store_true", help="real Russian Telegram spam -> data/spam_tg_<split>.csv")
    ap.add_argument("--spam-ru-name", default="alt-gnome/telegram-spam-20251030")
    args = ap.parse_args()
    if args.kaggle_zip:
        kaggle_2ch_pikabu(args.kaggle_zip)
    if not args.no_hf:
        toxic_okru()
    if args.spam_en:
        spam_en()
    if args.spam_ru:
        spam_ru(args.spam_ru_name)
