"""Evaluate the spam category on the SYNTHETIC dataset (see synth_spam.py).

1. Random 80/20 holdout (optimistic: test rows share templates with training).
2. Leave-one-family-out: train without one spam family (e.g. casino), test on it.
   This is the closer estimate of how the model meets a new kind of spam.
3. Optional (--toxic): joint spam + rude model, check that real non-toxic
   comments from 2ch/Pikabu are not flagged as spam, and that rude F1 holds.

    python scripts/eval_synthetic.py data/synthetic_spam.csv --toxic data/toxic_2ch_pikabu.csv
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modbot.classifier import OK, NgramModel  # noqa: E402
from modbot.eval import Scorer, label_of, read_rows  # noqa: E402

KW = dict(lemmatize=True, char_n=4)


def split(rows, seed, share=0.2):
    rows = rows[:]
    random.Random(seed).shuffle(rows)
    cut = int(len(rows) * (1 - share))
    return rows[:cut], rows[cut:]


def train(rows) -> NgramModel:
    m = NgramModel(categories=(), **KW)
    for r in rows:
        m.learn(r["text"], r["label"])
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--toxic", help="real toxicity CSV (text,label with rude/ok)")
    ap.add_argument("--threshold", type=float, default=0.6)
    args = ap.parse_args()
    rows = read_rows(args.csv)
    dt = args.threshold

    print("1) random holdout 80/20 (optimistic)")
    for seed in (0, 1, 2):
        tr, te = split(rows, seed)
        m, s = train(tr), Scorer()
        for r in te:
            s.add(r["label"], label_of(m, r["text"], dt))
        print(f"   seed {seed}: spam F1 {s.f1('spam'):.3f}")

    tox = read_rows(args.toxic) if args.toxic else []
    t_tr, t_te = split(tox, 0) if tox else ([], [])
    real_ok = [r for r in t_te if r["label"] == OK]
    print("2) leave one spam family out: recall on the unseen family, false positives on held-out ok"
          + (" (training also includes real 2ch/Pikabu comments)" if tox else ""))
    families = sorted({r["group"] for r in rows if r["label"] == "spam"})
    ok_tr, ok_te = split([r for r in rows if r["label"] == OK], 0)
    for fam in families:
        tr = [r for r in rows if r["label"] == "spam" and r["group"] != fam] + ok_tr + t_tr
        random.Random(0).shuffle(tr)
        m = train(tr)
        test_spam = [r for r in rows if r["group"] == fam]
        rec = sum(label_of(m, r["text"], dt) == "spam" for r in test_spam) / len(test_spam)
        fp = sum(label_of(m, r["text"], dt) == "spam" for r in ok_te) / len(ok_te)
        line = f"   {fam:22s} recall {rec:.2f}   false positives: synthetic ok {fp:.3f}"
        if real_ok:
            fpr = sum(label_of(m, r["text"], dt) == "spam" for r in real_ok) / len(real_ok)
            line += f", real ok {fpr:.3f}"
        print(line)

    if args.toxic:
        print("3) joint model: synthetic spam + real toxicity")
        for seed in (0, 1, 2):
            s_tr, s_te = split(rows, seed)
            t_tr, t_te = split(tox, seed)
            mix = s_tr + t_tr
            random.Random(seed).shuffle(mix)
            m = train(mix)
            real_ok = [r for r in t_te if r["label"] == OK]
            fp = sum(label_of(m, r["text"], dt) == "spam" for r in real_ok) / len(real_ok)
            s = Scorer()
            for r in t_te:
                s.add(r["label"], label_of(m, r["text"], dt))
            sp = Scorer()
            for r in s_te:
                sp.add(r["label"], label_of(m, r["text"], dt))
            print(f"   seed {seed}: real ok comments flagged as spam {fp:.3f}, rude F1 {s.f1('rude'):.3f}, "
                  f"spam F1 (synthetic) {sp.f1('spam'):.3f}")


if __name__ == "__main__":
    main()
