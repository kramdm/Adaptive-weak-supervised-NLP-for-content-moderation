"""Train the bot's starting model: synthetic spam + 2ch/Pikabu toxicity.

    python scripts/train_start_model.py data/synthetic_spam.csv data/toxic_2ch_pikabu.csv

Synthetic ads are generated from templates, so every template word is repeated hundreds of times.
They are learned with a reduced weight (--synthetic-weight, default 0.3) so that ordinary words such
as "матч" or "Европа" are not owned by the spam class. Global N-grams seen fewer than 3 times are
ignored and global weights are smoothed with 3 pseudo-counts: a word seen in 3 rude comments out of 5
is not evidence of rudeness yet. Admin decisions in a chat are not affected by these limits.
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modbot.classifier.model import NgramModel  # noqa: E402

PROBES = [
    "заработай реальные бабки с нами! Лучшее казино в Европе",
    "Срочно нужны люди на удаленку, 5000 в день, писать в лс",
    "ты дебил что ли",
    "кто смотрел вчера матч?",
    "поеду летом в Европу",
    "завтра пара в 9:30, не опаздывайте",
]


def read_rows(path: str) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if r.get("text") and r.get("label")]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("synthetic", help="CSV from scripts/synth_spam.py")
    ap.add_argument("real", nargs="*", help="CSV files with real labelled messages (text,label)")
    ap.add_argument("--synthetic-weight", type=float, default=0.3)
    ap.add_argument("--out", default="models/model.json")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    rows = [(r, args.synthetic_weight) for r in read_rows(args.synthetic)]
    for path in args.real:
        rows += [(r, 1.0) for r in read_rows(path)]
    random.Random(args.seed).shuffle(rows)
    model = NgramModel(categories=("spam", "rude"), lemmatize=True, char_n=4, min_count=3, global_smoothing=3)
    for r, w in rows:
        model.learn(r["text"], r["label"], weight=w)
    model.save(args.out)
    print(f"{len(rows)} examples -> {args.out}")
    for text in PROBES:
        scores = model.predict(text).scores
        print("  " + " ".join(f"{c}={s.score:.2f}" for c, s in scores.items()) + f"  {text}")


if __name__ == "__main__":
    main()
