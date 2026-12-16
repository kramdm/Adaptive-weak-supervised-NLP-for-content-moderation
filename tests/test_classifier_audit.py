import pytest

from modbot.classifier import NgramModel


def production():
    return NgramModel(min_count=3, global_smoothing=3, category_inclusion={"spam": .8})


def test_confirmations_never_erase_rare_feature():
    model = production()
    weights = []
    for i in range(15):
        model.learn("приз", "spam", chat_id=10)
        weights.append(model.weight(("приз",), "spam", 10)[0])
        if i < 11:
            assert model.weight(("приз",), "spam", 11)[0] == 0
    assert weights == sorted(weights)
    assert weights[0] > 0


def test_strong_counterevidence_is_retained():
    model = production()
    for _ in range(30):
        model.learn("помощь", "not_spam")
    model.learn("помощь", "spam", chat_id=1)
    assert not model.predict("помощь", 1).scores["spam"].matches


def test_unrelated_examples_do_not_change_local_blend():
    model = production()
    for _ in range(24):
        model.learn("акция", "spam")
    model.learn("акция", "ok", chat_id=1, share=False)
    before = model.weight(("акция",), "spam", 1)
    for _ in range(100):
        model.learn("другое", "ok", chat_id=1, share=False)
    assert before[0] > 0
    assert model.weight(("акция",), "spam", 1) == before


def test_no_partial_support_no_zero_division():
    model = NgramModel(smoothing=0)
    model.learn("дом", "not_spam")
    assert model.predict("дом").scores["rude"].score == 0


@pytest.mark.parametrize("value", [None, 0.0])
def test_word_rule_suppresses_character_fallback(value, tmp_path):
    model = NgramModel(char_n=4)
    for _ in range(4):
        model.learn("выигрыш", "spam")
    if value is None:
        model.block("выигрыш", "spam")
    else:
        model.set_weight("выигрыш", "spam", value)
    model.save(tmp_path / "m.json")
    model = NgramModel.load(tmp_path / "m.json")
    assert model.predict("выигрыш").scores["spam"].score == 0
    assert model.predict("выигрышный").scores["spam"].score > 0
    model.unblock("выигрыш", "spam")
    assert model.predict("выигрыш").scores["spam"].score > 0


@pytest.mark.parametrize("ctx", [("first_msg",), ("new_member",), ("first_msg", "new_member")])
def test_membership_alone_cannot_trigger_moderation(ctx):
    from modbot.policy import Action, CategorySettings, decide
    model = production()
    model.learn("оскорбление", "rude", chat_id=10, context=ctx)
    prediction = model.predict("привет", 10, ctx)
    assert prediction.scores["rude"].score == 0
    assert model.weight(("оскорбление",), "rude", 10)[0] == 0
    model.learn("оскорбление", "rude", chat_id=10, context=ctx)
    assert decide(prediction, {}).action == Action.NONE
    settings = {"rude": CategorySettings(auto_threshold=.5, auto_action=Action.DELETE_BAN)}
    assert decide(prediction, settings).action == Action.NONE
    assert decide(model.predict("оскорбление", 10, ctx), settings).action == Action.DELETE_BAN


def test_patterns_only_show_active_rule():
    model = NgramModel()
    model.learn("приз", "spam")
    model.set_weight("приз", "spam", .9)
    model.block("другое", "spam")
    assert model.patterns("spam", contains="приз") == [
        {"ngram": "приз", "weight": .9, "counts": "manual"}]


def test_rule_normalization():
    model = NgramModel()
    model.set_weight("п\u200bриз", "spam", 1)
    assert model.predict("приз").scores["spam"].score == 1
    model.set_weight("<first_msg>", "spam", .9)
    assert model.predict("тест", context=("first_msg",)).scores["spam"].score > 0
    for phrase in ["", "три разных слова"]:
        with pytest.raises(ValueError):
            model.block(phrase, "spam")


@pytest.mark.parametrize("value", [float("inf"), float("nan"), -1, 2])
def test_invalid_weights(value):
    model = NgramModel()
    with pytest.raises(ValueError):
        model.set_weight("пример", "spam", value)
    assert not model.manual
