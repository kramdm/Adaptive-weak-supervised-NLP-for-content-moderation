import asyncio
from pathlib import Path

import pytest
from aiogram.methods import SendMessage
from modbot.bot import build
from modbot.classifier import NgramModel
from modbot.classifier.address import NEGATIVES
from modbot.config import Settings
from modbot.policy import Action, decide
from modbot.why import RecentScores
from scripts.e2e_check import ADMIN, GROUP, FakeSession, msg, upd

TEXT = "Вы еблан и бездарь, ничего не понимаете в настоящей науке"
CONTEXT = ("first_msg", "new_member")


def trained():
    model = NgramModel(min_count=3, global_smoothing=3)
    for _ in range(11):
        model.learn("еблан", "rude")
    model.learn("еблан", "ok")
    model.learn("бездарь", "ok")
    return model


def test_newcomer_context_only_for_spam():
    model = trained()
    model.set_weight("<first_msg>", "spam", 1)
    model.set_weight("<new_member>", "rude", 1)
    base = model.predict(TEXT)
    new = model.predict(TEXT, context=CONTEXT)
    assert new.scores["rude"] == base.scores["rude"]
    assert new.scores["spam"].score > base.scores["spam"].score
    assert decide(new, {}).action == Action.ALERT
    assert {x.ngram for x in new.scores["rude"].matches} == {"еблан", "бездарь"}
    assert model.predict("вы еблан" + " пример"*40).scores["rude"].score > .5


def test_weak_label_and_serialization(tmp_path):
    m = trained()
    m.learn(TEXT, "rude", chat_id=3, context=CONTEXT)
    assert ("<new_member>",) not in m.counts["3"]
    m.save(tmp_path / "test.json")
    restored = NgramModel.load(tmp_path / "test.json")
    assert restored.predict("в настоящей науке", 3).scores["rude"].score == 0
    assert restored.predict(TEXT, 3).scores["rude"].score > .5
    assert restored.predict(TEXT, 3).scores == m.predict(TEXT, 3).scores
    restored.learn("новоеслово", "rude", chat_id=3)
    assert not restored.predict("новоеслово", 3).scores["rude"].matches
    restored.learn("новоеслово", "rude", chat_id=3)
    assert restored.predict("новоеслово", 3).scores["rude"].matches


def test_negative_feedback_and_manual_rules():
    m = trained()
    assert m.predict("вы бездарь").scores["rude"].score > .5
    m.block("бездарь", "rude")
    assert not m.predict("вы бездарь").scores["rude"].matches
    m.unblock("бездарь", "rude")
    m.learn("вы бездарь", "ok", chat_id=8, share=False)
    assert not m.predict("вы бездарь", 8).scores["rude"].matches
    assert m.predict("вы бездарь", 9).scores["rude"].matches


@pytest.mark.parametrize("text", [*NEGATIVES, "Он сказал ты идиот", "ты просто молодец"])
def test_protected(text):
    m = trained()
    for _ in range(5):
        m.learn("ты не идиот", "rude")
        m.learn("ты просто", "rude")
    assert m.predict(text).scores["rude"].score == 0
    assert m.predict("ты не идиот но ты еблан").scores["rude"].score >= .5


def test_recent_scores_expire(monkeypatch):
    scores = RecentScores()
    monkeypatch.setattr("modbot.why.time.monotonic", lambda: 0)
    scores.remember((1, 2), "abc", CONTEXT, "33%")
    assert scores.get((1, 2), "abc") == (CONTEXT, "33%")
    assert not scores.get((1, 2), "def")
    monkeypatch.setattr("modbot.why.time.monotonic", lambda: 3601)
    assert not scores.get((1, 2), "abc")


def test_why_preserves_initial_result(tmp_path):
    async def run():
        app = build(Settings(bot_token="123456:fake", database_path=":memory:",
                             model_path=str(tmp_path / "test.json")))
        app.bot.session = session = FakeSession()
        model = app.svc.model
        model.set_weight("<first_msg>", "spam", 1)
        target = msg(30, "привет")
        await app.dp.feed_update(app.bot, upd(message=target))
        session.take()
        model.block("<first_msg>", "spam")
        await app.dp.feed_update(app.bot, upd(message=msg(31, "/why", ADMIN, reply_to=target)))
        reply = next(c.text for c in session.take() if isinstance(c, SendMessage))
        assert "Исходная оценка" in reply and "первое сообщение" in reply
        assert app.svc.storage.find_message(GROUP.id, 30) is None
        app.svc.storage.save_message(GROUP.id, 30, 1, "tester", "привет", CONTEXT)
        app.recent_scores = RecentScores()
        await app.dp.feed_update(app.bot, upd(message=msg(32, "/why", ADMIN, reply_to=target)))
        assert app.svc.storage.find_message(GROUP.id, 30)["context"] == ",".join(CONTEXT)
        assert any(isinstance(c, SendMessage) and "Пересчёт" in c.text for c in session.take())
    asyncio.run(run())
