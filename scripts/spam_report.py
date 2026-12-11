"""Detailed spam metrics on the SYNTHETIC set, our model vs the SGD baseline.

Joint model (synthetic spam + real 2ch/Pikabu toxicity), 80/20 splits, 3 seeds.
Reports precision / recall / F1 for spam, recall per spam type, false positive
rate per kind of hard negative, leave-one-type-out recall and masked spam.

    python scripts/spam_report.py data/synthetic_spam.csv data/toxic_2ch_pikabu.csv
"""

import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from synth_spam import translit_mask  # noqa: E402

from modbot.classifier import NgramModel  # noqa: E402
from modbot.eval import SgdBaseline, label_of, read_rows  # noqa: E402

DT = 0.6
SEEDS = (0, 1, 2)


def split(rows, seed, share=0.2):
    rows = rows[:]
    random.Random(seed).shuffle(rows)
    cut = int(len(rows) * (1 - share))
    return rows[:cut], rows[cut:]


class Models:
    def __init__(self, train):
        self.ng = NgramModel(categories=(), lemmatize=True, char_n=4)
        self.sgd = SgdBaseline(sorted({r["label"] for r in train}))
        for r in train:
            self.ng.learn(r["text"], r["label"])
            self.sgd.learn(r["text"], r["label"])

    def is_spam(self, which, text):
        return (label_of(self.ng, text, DT) if which == "ng" else self.sgd.predict(text)) == "spam"


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def mean(xs):
    return sum(xs) / len(xs)


def main():
    spam_rows, tox = read_rows(sys.argv[1]), read_rows(sys.argv[2])
    overall = defaultdict(list)
    fam_rec = defaultdict(lambda: defaultdict(list))
    neg_fp = defaultdict(lambda: defaultdict(list))
    masked = defaultdict(list)
    rnd = random.Random(0)
    for seed in SEEDS:
        s_tr, s_te = split(spam_rows, seed)
        t_tr, t_te = split(tox, seed)
        train = s_tr + t_tr
        random.Random(seed).shuffle(train)
        m = Models(train)
        test = s_te + t_te
        masked_texts = [translit_mask(r["text"], rnd) for r in s_te if r["label"] == "spam"]
        for w in ("ng", "sgd"):
            preds = [(r, m.is_spam(w, r["text"])) for r in test]
            tp = sum(p and r["label"] == "spam" for r, p in preds)
            fp = sum(p and r["label"] != "spam" for r, p in preds)
            fn = sum(not p and r["label"] == "spam" for r, p in preds)
            overall[w].append(prf(tp, fp, fn))
            groups = defaultdict(list)
            for r, p in preds:
                g = r.get("group") or ("real:" + r["label"])
                groups[g].append(p)
            for g, ps in groups.items():
                (fam_rec if g.startswith("spam:") else neg_fp)[g][w].append(mean(ps))
            masked[w].append(mean([m.is_spam(w, t) for t in masked_texts]))

    print(f"Spam, random 80/20 holdout, mean of seeds {SEEDS} (DT={DT})")
    print("model       precision  recall  F1")
    for w, name in (("ng", "N-grams"), ("sgd", "SGD")):
        p, r, f = (mean([x[i] for x in overall[w]]) for i in range(3))
        print(f"{name:10s}  {p:.3f}      {r:.3f}   {f:.3f}   (F1 by seed {[round(x[2], 3) for x in overall[w]]})")
    print("\nRecall by spam type (holdout):")
    for g in sorted(fam_rec):
        print(f"  {g[5:]:12s} N-grams {mean(fam_rec[g]['ng']):.2f}   SGD {mean(fam_rec[g]['sgd']):.2f}")
    print("\nFalse positive rate by kind of non-spam (holdout):")
    for g in sorted(neg_fp):
        print(f"  {g:24s} N-grams {mean(neg_fp[g]['ng']):.3f}   SGD {mean(neg_fp[g]['sgd']):.3f}")
    print(f"\nFully masked spam caught: N-grams {mean(masked['ng']):.2f}   SGD {mean(masked['sgd']):.2f}")

    print("\nLeave one spam type out (seed 0): recall on the unseen type")
    t_tr, _ = split(tox, 0)
    ok_tr = [r for r in spam_rows if r["label"] != "spam"]
    ok_tr, _ = split(ok_tr, 0)
    for fam in sorted({r["group"] for r in spam_rows if r["label"] == "spam"}):
        train = [r for r in spam_rows if r["label"] == "spam" and r["group"] != fam] + ok_tr + t_tr
        random.Random(0).shuffle(train)
        m = Models(train)
        test = [r["text"] for r in spam_rows if r["group"] == fam]
        print(f"  {fam[5:]:12s} N-grams {mean([m.is_spam('ng', t) for t in test]):.2f}   "
              f"SGD {mean([m.is_spam('sgd', t) for t in test]):.2f}")


if __name__ == "__main__":
    main()
