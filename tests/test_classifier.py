from modbot.classifier import OK, NgramModel, normalize, tokenize
from modbot.eval import prequential, read_rows
from modbot.policy import Action, CategorySettings, decide

SPAM = [
    "Заработок от 5000 в день без вложений, пиши в лс",
    "Быстрый заработок без вложений, пиши в лс",
    "Пассивный доход без вложений, переходи t.me/money",
]
OKS = [
    "Всем привет, кто идёт сегодня на семинар?",
    "Спасибо за доклад, было интересно",
    "Дедлайн в пятницу, пиши если вопросы",
]
RUDE = ["Ты дебил, иди отсюда", "Заткнись, идиот", "Ну ты и тупой идиот"]


def trained(**kw) -> NgramModel:
    m = NgramModel(**kw)
    for t in SPAM:
        m.learn(t, "spam", chat_id=1)
    for t in RUDE:
        m.learn(t, "rude", chat_id=1)
    for t in OKS:
        m.learn(t, OK, chat_id=1)
    return m


def test_normalize_handles_obfuscation():
    assert normalize("ЗАРАБОТООООК") == "заработок"
    assert tokenize("зaрaбoтoк") == ["заработок"]  # Latin a/o inside a Cyrillic word
    assert tokenize("hello world") == ["hello", "world"]  # plain English untouched
    assert tokenize("пиши @hr_manager t.me/x https://a.b/c 5000") == ["пиши", "<mention>", "<url>", "<url>", "<num>"]


def test_spam_scores_high_and_is_explained():
    m = trained()
    p = m.predict("Заработок без вложений, пиши в лс")
    assert p.top.category == "spam"
    assert p.scores["spam"].score > 0.5
    assert p.scores["spam"].score > p.scores["rude"].score
    reasons = [r.ngram for r in p.scores["spam"].top_reasons()]
    # greedy longest-first matching, left to right, as in the paper
    assert any("вложений" in r or "заработок" in r for r in reasons)


def test_clean_text_scores_low():
    m = trained()
    p = m.predict("Спасибо, увидимся на семинаре в пятницу")
    assert p.top.score < 0.5


def test_longest_match_masks_shorter():
    m = trained()
    p = m.predict("без вложений")
    grams = [x.ngram for x in p.scores["spam"].matches]
    assert grams == ["без вложений"]


def test_learning_is_incremental():
    m = NgramModel()
    before = m.predict("купи слона недорого").scores["spam"].score
    m.learn("купи слона недорого", "spam")
    after = m.predict("купи слона недорого").scores["spam"].score
    assert before == 0 and after > 0.5


def test_chat_correction_overrides_global():
    m = trained()
    for i in range(80):
        m.learn(f"заработок на бирже за неделю {i}", OK, chat_id=42, share=False)
    glob = m.predict("заработок").scores["spam"].score
    local = m.predict("заработок", chat_id=42).scores["spam"].score
    assert local < glob
    assert m.predict("заработок", chat_id=42).scores["spam"].matches == []


def test_untrusted_chat_does_not_move_global():
    m = trained()
    m.learn("заработок без вложений", OK, chat_id=99, trust=0.0)
    assert m.predict("заработок без вложений").top.category == "spam"


def test_manual_block_and_weight():
    m = trained()
    m.block("без вложений", "spam")
    grams = [x.ngram for x in m.predict("без вложений").scores["spam"].matches]
    assert "без вложений" not in grams
    m.set_weight("купи слона", "spam", 1.0)
    p = m.predict("купи слона")
    assert p.scores["spam"].matches[0].source == "manual"


def test_save_load_roundtrip(tmp_path):
    m = trained()
    m.block("пиши", "spam")
    path = tmp_path / "m.json"
    m.save(path)
    m2 = NgramModel.load(path)
    t = "Заработок без вложений, пиши в лс"
    assert m2.predict(t).to_dict() == m.predict(t).to_dict()
    files = m2.export_dictionaries(tmp_path / "dict")
    assert (tmp_path / "dict" / "spam.txt").read_text(encoding="utf-8")


def test_patterns_for_inspection():
    m = trained()
    rows = m.patterns("spam", contains="вложений")
    assert rows and all("вложений" in r["ngram"] for r in rows)


def test_policy_thresholds():
    m = trained()
    p = m.predict("Заработок без вложений, пиши в лс")
    s = p.scores["spam"].score
    assert decide(p, {"spam": CategorySettings(alert_threshold=0.3)}).action == Action.ALERT
    d = decide(p, {"spam": CategorySettings(alert_threshold=0.3, auto_threshold=s - 0.01, auto_action=Action.DELETE_BAN)})
    assert d.action == Action.DELETE_BAN and d.category == "spam"
    assert decide(p, {"spam": CategorySettings(alert_threshold=1.01), "rude": CategorySettings(alert_threshold=1.01)}).action == Action.NONE


def test_prequential_on_sample():
    rows = read_rows("data/sample.csv")
    out = prequential(rows, NgramModel(categories=()), threshold=0.5)
    rep = out["ngram"]
    assert rep["n"] == len(rows)
    assert rep["macro_f1_violations"] > 0.5


def test_normalize_separators_stars_phones_caps():
    assert tokenize("д.е.б.и.л ты") == ["дебил", "ты"]
    assert tokenize("д е б и л") == ["дебил"]
    assert tokenize("х*й") == ["хй"]
    assert tokenize("звони +7 (999) 123-45-67 🔥🔥") == ["звони", "<phone>", "<emoji>"]
    assert tokenize("ТЫ ВООБЩЕ НОРМАЛЬНЫЙ ИЛИ НЕТ")[-1] == "<caps>"
    assert tokenize("т.е. так") == ["т", "е", "так"]


def test_lemmatization():
    assert tokenize("Дебилы тупые", lemmatize=True) == ["дебил", "тупой"]
    assert tokenize("т.е. так", lemmatize=True) == ["т", "е", "так"]  # short tokens untouched


def test_char_ngrams_catch_unseen_word_and_explain():
    m = NgramModel(char_n=4, lemmatize=True)
    for t in ["ты дебил", "дебил полный", "вот дебил"]:
        m.learn(t, "rude")
    for t in ["хорошая погода", "добрый вечер", "полный зал"]:
        m.learn(t, OK)
    p = m.predict("дебилоид")  # never seen as a word
    assert p.scores["rude"].score > 0.5
    assert p.scores["rude"].matches[0].ngram.startswith("дебилоид") and "(~" in p.scores["rude"].matches[0].ngram


def test_context_tokens_are_learned():
    m = NgramModel()
    for i in range(5):
        m.learn(f"купите {i}", "spam", context=("first_msg",))
        m.learn(f"привет {i}", OK)
    with_ctx = m.predict("здравствуйте", context=("first_msg",)).scores["spam"]
    without = m.predict("здравствуйте").scores["spam"]
    assert with_ctx.score > without.score
    assert any(x.ngram == "<first_msg>" for x in with_ctx.matches)


def test_deobfuscation_lookalike_symbols():
    from modbot.classifier.deobfuscate import deobfuscate

    cases = {
        "/7poBeguTe cTpuM": "проведите стрим",
        "TaJlaHT u }|{u3Hb": "талант и жизнь",
        "Me4Ta yBugeTb -)Ty 4acTb": "мечта увидеть эту часть",
        "cBol-0 HoByl-0 pa6oTy": "свою новую работу",
        "Заработок без вложений, nuwu B Jlc": "Заработок без вложений, пиши в лс",
        "9 TBou’ gpyr To}|{e": "я твой друг тоже",
    }
    for masked, plain in cases.items():
        decoded, obf = deobfuscate(masked)
        assert obf and decoded == plain, (masked, decoded)


def test_deobfuscation_leaves_normal_text_alone():
    from modbot.classifier.deobfuscate import deobfuscate

    for t in [
        "Купил новый iPhone, YouTube работает",
        "I will see you tomorrow at the GitHub meetup",
        "Скидка 10к на 2-й заказ :-) ссылка https://example.org/Ab3",
        "Привет! Как дела? :-)",
        "Встреча в 9 утра, аудитория 304",
    ]:
        assert deobfuscate(t) == (t, False)


def test_masked_message_gets_obf_token_and_numbers_survive():
    toks = tokenize("/7pogaM aKKayHTbl 3a 20$, nuwu +7 909 204-88-48")
    assert toks == ["продам", "аккаунты", "за", "<num>", "пиши", "<phone>", "<obf>"]


def test_min_count_global_only_and_chat_rules_unknown_grams():
    m = NgramModel(categories=("spam",), min_count=3, global_smoothing=3)
    m.learn("купите курс похудения", "spam", chat_id=1)
    # the joint model needs 3 sightings, the chat that made the decision does not
    assert m.predict("купите курс похудения").scores["spam"].score == 0
    assert m.predict("купите курс похудения", chat_id=2).scores["spam"].score == 0
    assert m.predict("купите курс похудения", chat_id=1).scores["spam"].score > 0.5
    for _ in range(2):
        m.learn("купите курс похудения", "spam", chat_id=3)
    assert m.predict("купите курс похудения").scores["spam"].score > 0.5


def test_char_ngrams_skip_known_words():
    m = NgramModel(categories=("rude",), char_n=4, char_max_known=3)
    for _ in range(5):
        m.learn("жопа", "rude")
        m.learn("европа", "ok")
    # "европа" is known as ok, so its "опа$" ending must not make it rude
    assert m.predict("европа").scores["rude"].score == 0


def test_partial_label_counts_only_against_its_category():
    m = NgramModel(categories=("spam", "rude"))
    for _ in range(3):
        m.learn("ты дебил", "rude")
        m.learn("ты дебил", "not_spam")  # a "not spam" message may still be rude
    assert "not_spam" not in m.categories
    assert m.predict("дебил").scores["rude"].score > 0.5


def test_chat_decision_works_under_strict_spam_inclusion():
    m = NgramModel(categories=("spam",), category_inclusion={"spam": 0.8}, min_count=3, global_smoothing=3)
    for _ in range(5):
        m.learn("купите курс", "spam")
    before = m.predict("купите курс гараж", chat_id=1).scores["spam"].score
    m.learn("продам гараж звоните", "spam", chat_id=1)
    assert m.predict("купите курс гараж", chat_id=1).scores["spam"].score >= before
    assert m.predict("продам гараж звоните", chat_id=1).scores["spam"].score > 0.5


def test_translit_is_decoded_and_english_is_not():
    pytest = __import__("pytest")
    pytest.importorskip("pymorphy3")
    from modbot.classifier.translit import detranslit

    text, ok = detranslit("Zarabotok bez vlozhenii v shapke profilya")
    assert ok and text == "Заработок без вложений в шапке профиля"
    for en in ("Hello everyone, the seminar is moved to Friday", "iPhone 15 Pro Max", "Free money, click the link"):
        assert detranslit(en) == (en, False)
    assert "<translit>" in tokenize("Zarabotok bez vlozhenii v shapke profilya")
    assert "заработок" in tokenize("Zarabotok bez vlozhenii v shapke profilya")
