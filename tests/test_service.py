from modbot.classifier import OK, NgramModel
from modbot.policy import Action
from modbot.service import ModerationService
from modbot.storage import Storage

CHAT = -100123


def svc(tmp_path=None) -> ModerationService:
    m = NgramModel(categories=("spam", "rude"))
    for t in ["Заработок без вложений, пиши в лс", "Быстрый заработок, пиши в лс", "Доход без вложений t.me/x"]:
        m.learn(t, "spam")
    for t in ["Ты дебил", "Заткнись, идиот"]:
        m.learn(t, "rude")
    for t in ["Всем привет, когда семинар?", "Спасибо за доклад", "Пиши, если будут вопросы"]:
        m.learn(t, OK)
    st = Storage(":memory:")
    st.upsert_chat(CHAT, "Тестовый чат", None)
    return ModerationService(m, st, save_path=str(tmp_path / "m.json") if tmp_path else None, save_every=1)


def test_clean_message_is_not_stored():
    s = svc()
    a = s.assess(CHAT, 1, 7, "u", "Когда следующий семинар?")
    assert a.decision.action == Action.NONE and a.message_ref is None


def test_spam_creates_alert_with_explanation():
    s = svc()
    a = s.assess(CHAT, 2, 7, "u", "Заработок без вложений, пиши в лс")
    assert a.decision.action == Action.ALERT and a.decision.category == "spam"
    assert s.storage.alert(a.alert_id)["status"] == "open"
    st = s.storage.settings(CHAT, s.categories)["spam"]
    text = s.alert_text(a, "Тестовый чат", "https://t.me/c/123/2", "u", "Заработок без вложений, пиши в лс", st)
    assert "Спам" in text and "Причины" in text and "авто от выкл" in text


def test_auto_threshold_triggers_auto_action():
    s = svc()
    s.update_setting(CHAT, "spam", "alert", "50")
    s.update_setting(CHAT, "spam", "auto", "60")
    a = s.assess(CHAT, 3, 7, "u", "Заработок без вложений, пиши в лс")
    assert a.decision.action == Action.DELETE_BAN


def test_settings_validation():
    s = svc()
    s.update_setting(CHAT, "rude", "alert", "70")
    try:
        s.update_setting(CHAT, "rude", "auto", "50")
        assert False, "auto below alert must fail"
    except ValueError:
        pass
    assert s.storage.settings(CHAT, s.categories)["rude"].alert_threshold == 0.7
    assert "Грубость" in s.settings_text(CHAT)


def test_not_violation_feedback_lowers_score(tmp_path):
    s = svc(tmp_path)
    text = "Пиши в лс, расскажу про семинар"
    before = s.model.predict(text, CHAT).scores["spam"].score
    ref = s.storage.save_message(CHAT, 4, 7, "u", text)
    for _ in range(3):
        assert s.feedback(ref, CHAT, 1, "not_violation", "spam") == OK
    after = s.model.predict(text, CHAT).scores["spam"].score
    assert after < before
    assert s.storage.feedback_count() == 3
    assert (tmp_path / "m.json").exists()  # save_every=1


def test_untrusted_chat_feedback_stays_local():
    s = svc()
    s.storage.set_chat_field(CHAT, "share_to_global", 0)
    text = "Заработок без вложений"
    ref = s.storage.save_message(CHAT, 5, 7, "u", text)
    g_before = s.model.predict(text).scores["spam"].score
    for _ in range(5):
        s.feedback(ref, CHAT, 1, "not_violation", None)
    assert s.model.predict(text).scores["spam"].score == g_before


def test_member_context_first_and_new():
    s = svc()
    assert s.storage.member_context(CHAT, 55) == ("first_msg",)
    assert s.storage.member_context(CHAT, 55) == ()
    s.storage.member_joined(CHAT, 66)
    assert s.storage.member_context(CHAT, 66) == ("first_msg", "new_member")
    assert s.storage.member_context(CHAT, 66) == ("new_member",)


def test_feedback_learns_with_context():
    s = svc()
    ref = s.storage.save_message(CHAT, 9, 7, "u", "здравствуйте всем", ("first_msg",))
    for _ in range(3):
        s.feedback(ref, CHAT, 1, "reply_command", "spam")
    assert any(m.ngram == "<first_msg>" for m in s.model.predict("добрый день", CHAT, ("first_msg",)).scores["spam"].matches)

def test_smart_word_and_phrases():
    m = NgramModel(categories=("spam", "rude"))
    for _ in range(10):
        m.learn("самый умный", "rude")
    assert m.predict("умный дом").scores["rude"].score == 0
    assert m.predict("самый умный").scores["rude"].score > .5
    m.set_weight("умный", "rude", .99)
    assert m.predict("умный").scores["rude"].score > .5


def test_masks():
    from modbot.classifier.model import restore_masks
    for masked in ("х*й", "х у й", "х\u200bуй", "x#й"):
        assert restore_masks(masked) == "хуй"
    assert restore_masks("бл*ть") == "блядь"
    assert restore_masks("страх йога пизанская башня") == "страх йога пизанская башня"


def test_contact_entities():
    from types import SimpleNamespace as NS
    from modbot.bot import emoji_contact
    e = NS(type="custom_emoji")
    link = NS(type="text_link", url="https://t.me/m/test")
    msg = NS(entities=[e]*12, text="🌟"*12, caption=None, caption_entities=[])
    assert not emoji_contact(msg)
    msg.entities.append(link)
    assert emoji_contact(msg)
    msg.entities = [e]
    msg.text = "🌟 https://t.me/m/test"
    assert not emoji_contact(msg)
    msg.entities = []
    msg.caption_entities = [e]*12
    msg.caption, msg.text = msg.text, None
    assert emoji_contact(msg)


def test_emoji_manual_review():
    service = svc()
    service.update_setting(CHAT, "spam", "auto", "71")
    for i, text in enumerate(("Спасибо за доклад", "Заработок без вложений, пиши в лс")):
        a = service.assess(CHAT, 100+i, 55, "A", text, review_emoji=True)
        assert a.alert_id and a.emoji_review and a.decision.action == Action.ALERT
