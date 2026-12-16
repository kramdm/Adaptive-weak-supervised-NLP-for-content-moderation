import pytest

from modbot.classifier import NgramModel
from modbot.classifier.translit import detranslit


@pytest.mark.parametrize("text", [
    "mamky ebal", "mamku ebal", "mamky yebal", "мамку ebal", "MAMKY EBAL", "mamky, ebal!",
])
def test_short_transliterated_phrases(text):
    model = NgramModel(lemmatize=True)
    model.set_weight("ебал", "rude", .85)
    pred = model.predict(text)
    assert pred.tokens[:2] == model.tokens("мамку ебал")
    assert "<translit>" in pred.tokens
    assert pred.scores["rude"].score >= .5
    assert pred.scores["spam"].score == 0
    model.block("ебал", "rude")
    assert not model.predict(text).scores["rude"].matches


@pytest.mark.parametrize("text", [
    "Hello Ebal", "The name is Ebal", "Ebal", "телефон iPhone 15 Pro Max",
    "Пример @ebal https://example.org/ebal #ebal", "Логин test_ebal_1",
    "сайт ebal.com и t.me/ebal", "Привет, myEbal", "обычный русский текст",
])
def test_keep_identifiers_and_english(text):
    assert detranslit(text) == (text, False)


def test_no_new_automatic_label():
    model = NgramModel()
    assert not model.predict("mamky ebal").scores["rude"].matches
    model.learn("mamky ebal", "rude")
    assert model.predict("мамку ебал").scores["rude"].matches
