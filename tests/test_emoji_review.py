import asyncio

import pytest
from aiogram.methods import BanChatMember, DeleteMessage, SendMessage
from aiogram.types import MessageEntity

from modbot.bot import build
from modbot.classifier import NgramModel
from modbot.config import Settings
from modbot.emoji_review import review_reason
from modbot.policy import Action, CategorySettings, decide
from scripts.e2e_check import ADMIN, GROUP, FakeSession, msg, upd


def custom(n, variants=1):
    return [MessageEntity(type="custom_emoji", offset=2*i, length=2,
                          custom_emoji_id=str(100+i%variants)) for i in range(n)]


def message(text, entities=None, caption=False):
    fields = {"caption": text, "text": None, "caption_entities": entities} if caption else {
        "text": text, "entities": entities}
    return msg(12, text).model_copy(update=fields)


@pytest.mark.parametrize("text", [
    "🔥💰💸🚀 Доход каждый день @manager",
    "💰"*8+" t.me/team",
    "1️⃣"*8+" @contact",
    "🔥"*8+" t.\u200bme/group",
    "🔥"*4+" Вакансия +7 (999) 123-45-67",
    "🚀"*4+" Бонус https://example.org",
])
def test_campaign(text):
    assert review_reason(message(text))


@pytest.mark.parametrize("text", [
    "👍"*50, "🥳"*10+" С днём рождения, @friend!",
    "👨‍👩‍👧‍👦"*3+" @friend", "Спасибо ❤️❤️❤️ @friend",
    "🏆"*10+" Фото нашей команды https://example.org",
    "📚 Запись семинара t.me/course", "🔥🔥🔥🔥 Доход вырос",
])
def test_benign(text):
    assert review_reason(message(text)) is None


def test_custom_artwork():
    assert review_reason(message("🌟"*12, custom(12, 6)))
    assert not review_reason(message("🌟"*12, custom(12)))
    assert not review_reason(message("🌟"*5+" @person", custom(5)))
    assert review_reason(message("🌟"*6+" @person", custom(6)))


def test_generic_reaction_does_not_trigger_spam():
    model = NgramModel()
    for _ in range(12):
        model.learn("💰", "spam", context=("first_msg",))
    p = model.predict("🥳", context=("first_msg",))
    assert p.scores["spam"].score > .7
    assert decide(p, {"spam": CategorySettings(auto_threshold=.7)}).action == Action.NONE


@pytest.mark.parametrize("caption", [False, True])
def test_hidden_link_only_alerts_on_edit(tmp_path, caption):
    async def run():
        bot = build(Settings(bot_token="123456:test-only", database_path=":memory:",
                             model_path=str(tmp_path / "model.json")))
        bot.bot.session = FakeSession()
        bot.svc.storage.mark_started(ADMIN.id)
        bot.svc.model.set_weight("<emoji>", "spam", 1)
        bot.svc.update_setting(GROUP.id, "spam", "auto", "71%")
        await bot.dp.feed_update(bot.bot, upd(message=message("Привет")))
        link = MessageEntity(type="text_link", offset=0, length=12, url="https://example.org/ad")
        edited = message("🌟"*6, custom(6)+[link], caption=caption)
        assert bot.svc.model.predict(edited.text or edited.caption).scores["spam"].score > .71
        await bot.dp.feed_update(bot.bot, upd(edited_message=edited))
        calls = bot.bot.session.take()
        assert not any(isinstance(c, (DeleteMessage, BanChatMember)) for c in calls)
        alerts = [c for c in calls if isinstance(c, SendMessage) and c.reply_markup]
        assert len(alerts) == 1 and "скрытая ссылка" in alerts[0].text
        assert "example.org" not in alerts[0].text
        assert bot.svc.storage.alert(1)["bot_action"] == "alert"
        bot.svc.storage.db.close()
    asyncio.run(run())


def test_ordinary_decoration_preserves_independent_action(tmp_path):
    b = build(Settings(bot_token="123456:test-only", database_path=":memory:",
                       model_path=str(tmp_path / "model.json")))
    b.svc.update_setting(GROUP.id, "spam", "auto", "71%")
    text = "🔥🔥🔥🔥 Доход @contact"
    reason = review_reason(message(text))
    assert reason
    plain = b.svc.assess(GROUP.id, 1, 42, "Test", text, review_emoji=reason, opaque_emoji=False)
    assert plain.decision.action == Action.ALERT and plain.emoji_review
    b.svc.model.set_weight("доход", "spam", 1)
    marked = b.svc.assess(GROUP.id, 2, 42, "Test", text, review_emoji=reason, opaque_emoji=False)
    assert marked.decision.action == Action.DELETE_BAN and not marked.emoji_review
    b.svc.storage.db.close()
