"""Deterministic holdout by model tokens. No production weights or chat records."""
import csv
import hashlib
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modbot.classifier import NgramModel


def main(data):
    m = NgramModel(lemmatize=True, char_n=4, min_count=3, global_smoothing=3,
                   category_inclusion={"spam": .8})
    test = []
    for name, cat in [("spam_tg_train", "spam"), ("toxic_2ch_pikabu", "rude"), ("synthetic_spam", None)]:
        groups = {}
        with (data / (name + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                tokens = tuple(m.tokens(row["text"]))
                if not tokens:
                    continue
                groups.setdefault(tokens, {}).setdefault(row["label"], row["text"])
        train = 0
        for tokens, rows in groups.items():
            if len(rows) != 1:
                continue
            label, text = next(iter(rows.items()))
            key = " ".join(tokens).encode()
            if int(hashlib.sha256(key).hexdigest(), 16) % 5 == 0:
                if cat:
                    test.append((cat, label == cat, tokens))
            else:
                train += 1
                if cat == "spam" and label == "ok":
                    label = "not_spam"
                m.learn(text, label, weight=1 if cat else .3)
        print(name, "train", train, "conflicting", sum(len(r)>1 for r in groups.values()), flush=True)
    for cat, cutoff in [("spam", .7), ("rude", .5)]:
        results = []
        reasons = Counter()
        words = Counter()
        lengths = Counter()
        missing = 0
        for kind, positive, tokens in test:
            if kind != cat:
                continue
            s = m._score_category(list(tokens), cat, None)
            if not positive and s.score >= cutoff:
                top = s.top_reasons(1)[0].ngram
                if top.isalpha() and len(top) < 25:
                    words[top] += 1
                reasons["char" if " (~" in top else "meta" if top.startswith("<") else "word"] += 1
            group = "1-5" if len(tokens)<=5 else "6-20" if len(tokens)<=20 else "21+"
            if positive:
                lengths[group, "pos"] += 1
                if s.score < cutoff:
                    lengths[group, "fn"] += 1
                    missing += not s.matches
            results.append((positive, s.score))
        print(cat, len(results), "FP top", dict(reasons))
        print("repeated FP terms", [(k,n) for k,n in words.most_common(10) if n>=3])
        print("FN without matches",missing, "lengths",dict(lengths))
        print("category threshold TP FP FN TN precision recall F1 FPR")
        for t in sorted({cutoff,.3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,.85}):
            tp = sum(pos and score >= t for pos, score in results)
            fp = sum(not pos and score >= t for pos, score in results)
            fn = sum(pos for pos, _ in results) - tp
            tn = len(results)-tp-fp-fn
            print(cat,t,tp,fp,fn,tn,*(round(x,4) for x in
                  (tp/max(1,tp+fp),tp/max(1,tp+fn),2*tp/max(1,2*tp+fp+fn),fp/max(1,fp+tn))))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else Path("data"))
