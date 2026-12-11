"""Before/after check for look-alike masking ("/7poBeguTe" = "проведите").

Trains on the synthetic spam + real toxicity training splits, then masks every
spam message of the test split with look-alike symbols (scripts/synth_spam.py,
translit_mask) and measures how many are still caught, with decoding off
(before) and on (after). Also checks that decoding does not create false
positives on real comments.

    python scripts/eval_obfuscation.py data/synthetic_spam.csv data/toxic_2ch_pikabu.csv
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from synth_spam import translit_mask  # noqa: E402

from modbot.classifier import OK, NgramModel  # noqa: E402
from modbot.classifier.deobfuscate import is_obfuscated  # noqa: E402
from modbot.eval import label_of, read_rows  # noqa: E402


def split(rows, seed, share=0.2):
    rows = rows[:]
    random.Random(seed).shuffle(rows)
    cut = int(len(rows) * (1 - share))
    return rows[:cut], rows[cut:]


def main() -> None:
    spam_rows, tox_rows = read_rows(sys.argv[1]), read_rows(sys.argv[2])
    dt = 0.6
    r = random.Random(0)
    for exclude_masked in (True, False):
        print("training WITHOUT masked examples" if exclude_masked else "training WITH ~10% masked spam")
        for seed in (0, 1, 2):
            s_tr, s_te = split(spam_rows, seed)
            t_tr, t_te = split(tox_rows, seed)
            if exclude_masked:
                s_tr = [x for x in s_tr if not is_obfuscated(x["text"])]
            train = s_tr + t_tr
            random.Random(seed).shuffle(train)
            res = []
            for deob in (False, True):
                m = NgramModel(categories=(), lemmatize=True, char_n=4, deobfuscate=deob)
                for x in train:
                    m.learn(x["text"], x["label"])
                masked = [translit_mask(x["text"], r) for x in s_te if x["label"] == "spam"]
                rec = sum(label_of(m, t, dt) == "spam" for t in masked) / len(masked)
                plain = [x["text"] for x in s_te if x["label"] == "spam" and not is_obfuscated(x["text"])]
                rec_plain = sum(label_of(m, t, dt) == "spam" for t in plain) / len(plain)
                real_ok = [x["text"] for x in t_te if x["label"] == OK]
                fp = sum(label_of(m, t, dt) == "spam" for t in real_ok) / len(real_ok)
                res.append(f"{'after ' if deob else 'before'}: masked spam caught {rec:.2f}, plain spam {rec_plain:.2f}, "
                           f"real ok flagged {fp:.3f}")
            print(f"  seed {seed}: " + " | ".join(res))
    flagged = sum(is_obfuscated(x["text"]) for x in tox_rows)
    print(f"real 2ch/Pikabu comments that look masked: {flagged} of {len(tox_rows)}")


if __name__ == "__main__":
    main()
