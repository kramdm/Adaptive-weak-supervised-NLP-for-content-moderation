"""Honest evaluation of spam detection on real Russian Telegram spam (alt-gnome/telegram-spam).

    python scripts/export_datasets.py --spam-ru --no-hf      # -> data/spam_tg_train.csv
    python scripts/eval_real_spam.py data/spam_tg_train.csv --toxic data/toxic_2ch_pikabu.csv \
        --synthetic data/synthetic_spam.csv --save models/model_real.json

What it does:
1. Drops exact duplicates (after normalisation) so the same ad cannot sit in both train and test.
2. Splits the real data 80/20 (seed 0). The test part is never used for training.
3. Scores three models on the test part:
   - an optional external comparison model supplied via --start,
   - the N-gram model retrained on real train + synthetic (weight 0.3) + 2ch/Pikabu toxicity;
     real "not spam" messages are learned as the partial label not_spam (they may still be rude),
   - SGD logistic regression on the same training data and the same lemma/bigram features (baseline).
4. Counts false alarms on ordinary messages that none of the models saw: 20% of 2ch/Pikabu and a
   hand-written set of benign messages with links and job talk (typical for a study chat).
With --save, writes the retrained N-gram model (all real rows, not only train) to that path.
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modbot.classifier.model import NgramModel  # noqa: E402
from modbot.classifier.normalize import normalize, tokenize  # noqa: E402
from modbot.classifier.translit import is_translit, to_translit  # noqa: E402

THRESHOLDS = (0.5, 0.6, 0.7, 0.8)

# Ordinary messages with links, money and job talk: written for this check, not used in training.
BENIGN = [
    "Ссылка на запись лекции: https://disk.yandex.ru/d/abc123",
    "Скинул презентацию в общий чат, вот ссылка https://docs.google.com/presentation/d/1x",
    "Кто-нибудь знает, где взять методичку по матану? Вроде была на сайте кафедры",
    "Вакансия стажёра в нашей лаборатории, подробности у научника",
    "Ищу подработку на лето, может кто посоветует что-то по специальности",
    "Сколько платят на стажировке в Яндексе, кто знает?",
    "Деньги за поездку скидываем старосте до пятницы, по 500 рублей",
    "Напишите мне в лс, если не можете прийти на консультацию",
    "Завтра семинар переносится на 14:00, аудитория 305",
    "Ребят, кто проходил курс по машинному обучению на Степике, норм?",
    "Вот статья, о которой говорили на паре https://arxiv.org/abs/2104.11882",
    "Работаю удалённо уже год, привыкаешь быстро",
    "Кто-то пробовал вкладываться в ОФЗ? Интересно, сколько реально выходит",
    "Кинь ссылку на гитхаб проекта, пожалуйста",
    "Конференция студентов, приём тезисов до 15 декабря: https://conf.example.org",
    "Зарплату на кафедре опять задержали, говорят",
    "Подскажите хороший банк для студенческой карты",
    "Продаю учебник по линейной алгебре, 300 рублей, пишите в лс",
    "Ставки на матч вчера обсуждали весь вечер, никто не угадал",
    "В Европу летом поедем, если визу дадут",
    "Дедлайн по курсовой продлили на неделю, ура",
    "Вот форма для записи на экзамен https://forms.gle/abc",
    "Нужен человек в команду на хакатон, пишите @username",
    "Кто знает, как получить налоговый вычет за обучение?",
    "Бесплатный вебинар от кафедры по карьере в IT в четверг",
]


# Ordinary English messages: translit detection must leave them alone.
ENGLISH = [
    "Hello everyone, the seminar is moved to Friday",
    "Check out this repo github.com/user/project",
    "Machine learning course on Coursera is great",
    "iPhone 15 Pro Max",
    "Deadline tomorrow, guys",
    "Does anyone have the slides from today?",
    "Thanks a lot, see you at the lab",
    "Linux Mint install guide",
    "Rust vs Go benchmark results",
    "Good morning! Coffee break at 11",
    "Meeting notes are in the shared folder",
    "Happy birthday Anna!",
    "Python or Java for the course project?",
    "Super Mario Bros speedrun tonight",
    "Moscow city tour starts at 10 am",
]


def read_rows(path: str) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if r.get("text") and r.get("label")]


def dedupe(rows: list[dict]) -> list[dict]:
    seen, out = set(), []
    for r in rows:
        key = normalize(r["text"])
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def split(rows: list[dict], seed: int, share: float) -> tuple[list[dict], list[dict]]:
    rows = rows[:]
    random.Random(seed).shuffle(rows)
    n = int(len(rows) * share)
    return rows[n:], rows[:n]


def report(name: str, scores: list[float], gold: list[bool], fp_sets: dict[str, list[float]]) -> None:
    print(f"\n{name}")
    for t in THRESHOLDS:
        tp = sum(s >= t and y for s, y in zip(scores, gold))
        fp = sum(s >= t and not y for s, y in zip(scores, gold))
        fn = sum(s < t and y for s, y in zip(scores, gold))
        p, r = tp / max(1, tp + fp), tp / max(1, tp + fn)
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        fps = "  ".join(f"FP {k} {sum(s >= t for s in v) / max(1, len(v)):.1%}" for k, v in fp_sets.items())
        print(f"  порог {t:.1f}: P={p:.3f} R={r:.3f} F1={f1:.3f}  {fps}")


class Sgd:
    """Logistic regression on the same lemma unigrams + bigrams (spam vs not spam)."""

    def __init__(self) -> None:
        from sklearn.feature_extraction.text import HashingVectorizer
        from sklearn.linear_model import SGDClassifier

        self.vec = HashingVectorizer(analyzer=self.features, n_features=2**20, alternate_sign=False, norm="l2")
        self.clf = SGDClassifier(loss="log_loss", alpha=1e-6, max_iter=20, random_state=0)

    @staticmethod
    def features(text: str) -> list[str]:
        t = tokenize(text, lemmatize=True)
        return t + [a + " " + b for a, b in zip(t, t[1:])]

    def fit(self, texts: list[str], labels: list[bool], weights: list[float]) -> None:
        self.clf.fit(self.vec.transform(texts), labels, sample_weight=weights)

    def scores(self, texts: list[str]) -> list[float]:
        return list(self.clf.predict_proba(self.vec.transform(texts))[:, 1])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("real", nargs="+", help="CSV with real messages (text,label: spam/ok)")
    ap.add_argument("--toxic", required=True)
    ap.add_argument("--synthetic", required=True)
    ap.add_argument("--synthetic-weight", type=float, default=0.3)
    ap.add_argument("--start", default=None)
    ap.add_argument("--test-share", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="use only this many real rows (quick run)")
    ap.add_argument("--spam-inclusion", type=float, nargs="+", default=[0.8],
                    help="IT for the spam category; several values = a grid (the first one is saved)")
    ap.add_argument("--no-sgd", action="store_true")
    ap.add_argument("--real-ok-weight", type=float, default=1.0, help="weight of real 'not spam' messages")
    ap.add_argument("--plain-ok", action="store_true",
                    help="learn real 'not spam' messages as ok (by default as not_spam: they may still be rude)")
    ap.add_argument("--save", help="write the retrained model, trained on all real rows")
    args = ap.parse_args(argv)

    real = dedupe([r for p in args.real for r in read_rows(p)])
    if args.limit:
        random.Random(args.seed).shuffle(real)
        real = real[: args.limit]
    real_train, real_test = split(real, args.seed, args.test_share)
    start = NgramModel.load(args.start) if args.start else None
    tox_train, tox_test = split(read_rows(args.toxic), args.seed, args.test_share)
    synthetic = read_rows(args.synthetic)
    n_spam = sum(r["label"] == "spam" for r in real)
    print(f"реальных сообщений после удаления дублей: {len(real)} (спам {n_spam}); тест {len(real_test)}")

    test_texts = [r["text"] for r in real_test]
    gold = [r["label"] == "spam" for r in real_test]
    tox_ok = [r["text"] for r in tox_test if r["label"] != "spam"]

    def ngram_scores(m: NgramModel, texts: list[str]) -> list[float]:
        out = []
        for t in texts:
            s = m.predict(t).scores.get("spam")
            out.append(s.score if s else 0.0)
        return out

    def fp_sets(score) -> dict[str, list[float]]:
        return {"2ch": score(tox_ok), "ссылки/работа": score(BENIGN)}

    if start is not None:
        report("Внешняя модель (проверьте отсутствие тестовых данных при обучении)",
               ngram_scores(start, test_texts), gold, fp_sets(lambda x: ngram_scores(start, x)))

    def train_rows(real_rows):
        rows = [
            (r if r["label"] == "spam" or args.plain_ok else {**r, "label": "not_spam"},
             1.0 if r["label"] == "spam" else args.real_ok_weight)
            for r in real_rows
        ]
        rows += [(r, 1.0) for r in tox_train]
        rows += [(r, args.synthetic_weight) for r in synthetic]
        random.Random(args.seed).shuffle(rows)
        return rows

    def fit_ngram(rows, spam_it: float) -> NgramModel:
        m = NgramModel(categories=("spam", "rude"), lemmatize=True, char_n=4, min_count=3, global_smoothing=3,
                       category_inclusion={"spam": spam_it})
        for r, w in rows:
            m.learn(r["text"], r["label"], weight=w)
        return m

    rows = train_rows(real_train)
    for spam_it in reversed(args.spam_inclusion):
        new = fit_ngram(rows, spam_it)
        report(f"N-граммы: реальные (train) + синтетика ×{args.synthetic_weight} + 2ch, IT спама {spam_it}",
               ngram_scores(new, test_texts), gold, fp_sets(lambda x: ngram_scores(new, x)))
        rude_gold = [r["label"] == "rude" for r in tox_test]
        rude = [new.predict(r["text"]).scores["rude"].score for r in tox_test]
        tp = sum(s >= 0.5 and y for s, y in zip(rude, rude_gold))
        fp = sum(s >= 0.5 and not y for s, y in zip(rude, rude_gold))
        fn = sum(s < 0.5 and y for s, y in zip(rude, rude_gold))
        print(f"  грубость на 2ch при 0.5: P={tp / max(1, tp + fp):.3f} R={tp / max(1, tp + fn):.3f} F1={2 * tp / max(1, 2 * tp + fp + fn):.3f}")

    # Translit: the same held-out real messages written in Latin letters ("Zarabotok bez vlozhenii")
    rng = random.Random(args.seed)
    tr_texts = [to_translit(t, rng) for t in test_texts]
    detected = sum(map(is_translit, tr_texts)) / max(1, len(tr_texts))
    en_detected = sum(map(is_translit, ENGLISH))
    print(f"\nТранслит: распознано {detected:.1%} отложенных сообщений, переписанных латиницей; "
          f"английских сообщений принято за транслит: {en_detected} из {len(ENGLISH)}")
    report("N-граммы на тех же отложенных сообщениях, переписанных транслитом",
           ngram_scores(new, tr_texts), gold, {"английские": ngram_scores(new, ENGLISH)})

    try:
        if args.no_sgd:
            raise ImportError
        sgd = Sgd()
    except ImportError:
        print("\nSGD пропущен: pip install scikit-learn")
    else:
        sgd.fit([r["text"] for r, _ in rows], [r["label"] == "spam" for r, _ in rows], [w for _, w in rows])
        report("SGD logistic на тех же леммах и биграммах (baseline)", sgd.scores(test_texts), gold, fp_sets(sgd.scores))
        report("SGD на транслите", sgd.scores(tr_texts), gold, {"английские": sgd.scores(ENGLISH)})

    print("\nПримеры ложных срабатываний новой модели (порог 0.7):")
    for t in BENIGN:
        p = new.predict(t).scores["spam"]
        if p.score >= 0.7:
            print(f"  {p.score:.2f} {t}  <- " + ", ".join(m.ngram for m in p.top_reasons(3)))

    if args.save:
        final = fit_ngram(train_rows(real), args.spam_inclusion[0])
        final.save(args.save)
        print(f"\nмодель на всех реальных данных сохранена: {args.save}")


if __name__ == "__main__":
    main()
