"""Evaluate the classifier on a labelled CSV stream.

Prequential (test-then-train) protocol, as in the MathWorks incremental text
classification example: each message is first predicted, then learned.
Optionally compares with an incremental linear baseline (SGD logistic
regression on hashed word 1-2 grams), which needs scikit-learn.

CSV columns: ``text``, ``label`` (category or ``ok``), optional ``chat_id``.

    python -m modbot.eval data/sample.csv --threshold 0.5 --baseline
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import Counter, deque
from dataclasses import dataclass, field

from .classifier import OK, NgramModel, tokenize


@dataclass
class Scorer:
    window: int = 500
    tp: Counter = field(default_factory=Counter)
    fp: Counter = field(default_factory=Counter)
    fn: Counter = field(default_factory=Counter)
    recent: deque = field(default_factory=deque)
    n: int = 0

    def add(self, gold: str, pred: str) -> None:
        self.n += 1
        if pred == gold:
            self.tp[gold] += 1
        else:
            self.fp[pred] += 1
            self.fn[gold] += 1
        self.recent.append(pred == gold)
        if len(self.recent) > self.window:
            self.recent.popleft()

    def f1(self, cat: str) -> float:
        tp, fp, fn = self.tp[cat], self.fp[cat], self.fn[cat]
        return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)

    def report(self, categories: list[str]) -> dict:
        per = {c: round(self.f1(c), 3) for c in categories}
        macro = sum(per.values()) / len(per) if per else 0.0
        return {
            "n": self.n,
            "f1": per,
            "macro_f1_violations": round(macro, 3),
            "window_accuracy": round(sum(self.recent) / max(1, len(self.recent)), 3),
        }


def read_rows(path: str) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if r.get("text") and r.get("label")]


def label_of(model: NgramModel, text: str, threshold: float, chat_id=None) -> str:
    top = model.predict(text, chat_id).top
    return top.category if top and top.score >= threshold else OK


class SgdBaseline:
    def __init__(self, classes: list[str]):
        from sklearn.feature_extraction.text import HashingVectorizer
        from sklearn.linear_model import SGDClassifier

        self.vec = HashingVectorizer(
            analyzer=lambda t: tokenize(t) + [a + " " + b for a, b in zip(tokenize(t), tokenize(t)[1:])],
            n_features=2**18,
            alternate_sign=False,
        )
        self.clf = SGDClassifier(loss="log_loss", alpha=1e-5)
        self.classes = classes
        self.fitted = False

    def predict(self, text: str) -> str:
        return self.clf.predict(self.vec.transform([text]))[0] if self.fitted else OK

    def learn(self, text: str, label: str) -> None:
        self.clf.partial_fit(self.vec.transform([text]), [label], classes=self.classes)
        self.fitted = True


def prequential(rows: list[dict], model: NgramModel, threshold: float, baseline: bool = False) -> dict:
    cats = sorted({r["label"] for r in rows} - {OK})
    for c in cats:
        model.add_category(c)
    ours = Scorer()
    base = SgdBaseline(cats + [OK]) if baseline else None
    base_scorer = Scorer()
    for r in rows:
        chat = r.get("chat_id") or None
        ours.add(r["label"], label_of(model, r["text"], threshold, chat))
        model.learn(r["text"], r["label"], chat_id=chat)
        if base:
            base_scorer.add(r["label"], base.predict(r["text"]))
            base.learn(r["text"], r["label"])
    out = {"ngram": ours.report(cats)}
    if base:
        out["sgd_baseline"] = base_scorer.report(cats)
    return out


def holdout(
    rows: list[dict], model: NgramModel, threshold: float, test_share: float, seed: int, baseline: bool = False
) -> dict:
    rows = rows[:]
    random.Random(seed).shuffle(rows)
    cut = int(len(rows) * (1 - test_share))
    cats = sorted({r["label"] for r in rows} - {OK})
    base = SgdBaseline(cats + [OK]) if baseline else None
    for r in rows[:cut]:
        model.learn(r["text"], r["label"], chat_id=r.get("chat_id") or None)
        if base:
            base.learn(r["text"], r["label"])  # one incremental pass, like the bot would see
    s, bs = Scorer(), Scorer()
    for r in rows[cut:]:
        s.add(r["label"], label_of(model, r["text"], threshold, r.get("chat_id") or None))
        if base:
            bs.add(r["label"], base.predict(r["text"]))
    out = {"ngram_holdout": s.report(cats)}
    if base:
        out["sgd_baseline_holdout"] = bs.report(cats)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--threshold", type=float, default=0.5, help="detection threshold DT, 0..1")
    ap.add_argument("--max-n", type=int, default=2)
    ap.add_argument("--inclusion", type=float, default=0.5, help="inclusion threshold IT, 0..1")
    ap.add_argument("--lemmatize", action="store_true", help="reduce words to lemmas (needs pymorphy3)")
    ap.add_argument("--char-n", type=int, default=0, help="character N-gram length, 0 = off")
    ap.add_argument("--char-weight", type=float, default=0.5)
    ap.add_argument("--mode", choices=["prequential", "holdout"], default="prequential")
    ap.add_argument("--test-share", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shuffle", action="store_true", help="shuffle rows before the prequential pass")
    ap.add_argument("--baseline", action="store_true", help="also run the SGD baseline (needs scikit-learn)")
    ap.add_argument("--save", help="save the trained model to this JSON path")
    ap.add_argument("--min-count", type=float, default=0.0, help="ignore global N-grams seen fewer times")
    ap.add_argument("--global-smoothing", type=float, default=None, help="smoothing for global weights")
    args = ap.parse_args(argv)

    rows = read_rows(args.csv)
    if args.shuffle:
        random.Random(args.seed).shuffle(rows)
    model = NgramModel(
        categories=(), max_n=args.max_n, inclusion_threshold=args.inclusion,
        lemmatize=args.lemmatize, char_n=args.char_n, char_weight=args.char_weight,
        min_count=args.min_count, global_smoothing=args.global_smoothing,
    )
    if args.mode == "prequential":
        result = prequential(rows, model, args.threshold, args.baseline)
    else:
        result = holdout(rows, model, args.threshold, args.test_share, args.seed, args.baseline)
    for name, rep in result.items():
        print(f"{name}: {rep}")
    if args.save:
        model.save(args.save)
        print(f"model saved to {args.save}")


if __name__ == "__main__":
    main()
