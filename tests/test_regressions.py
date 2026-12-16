import asyncio
import os

import pytest
from aiogram.exceptions import TelegramBadRequest
from aiogram.methods import BanChatMember, DeleteMessage
from aiogram.types import CallbackQuery

from modbot.bot import build
from modbot.classifier import NgramModel
from modbot.config import Settings
from modbot.policy import Action
from modbot.service import ModerationService, _parse_threshold
from modbot.storage import Storage
from scripts.e2e_check import ADMIN, GROUP, USER, FakeSession, msg, upd


@pytest.mark.parametrize("value,expected", [("1%", .01), ("1", 1), ("0,5%", .005), ("75", .75)])
def test_threshold(value, expected):
    assert _parse_threshold(value) == expected


@pytest.mark.parametrize("value", ["1%%", "2%0", "nan", "101%", "0"])
def test_bad_threshold(value):
    with pytest.raises(ValueError):
        _parse_threshold(value)


def test_replay_immutable_events(tmp_path):
    db = tmp_path / "test.sqlite3"
    path = tmp_path / "model.json"
    st = Storage(db)
    st.upsert_chat(1, "test", None)
    ref = st.save_message(1, 2, 3, "user", "first", ("first_msg",))
    service = ModerationService(NgramModel(categories=["spam"]), st, path)
    service.save()
    service.feedback(ref, 1, 4, "alert_confirm", "spam")
    st.set_chat_field(1, "share_to_global", 0)
    st.save_message(1, 2, 3, "user", "second")
    service.feedback(ref, 1, 4, "not_violation", None)
    expected = service.model.to_dict()
    st.db.close()
    for _ in range(2):
        recovered = ModerationService(NgramModel.load(path), Storage(db), path)
        assert recovered.model.to_dict() == expected
        recovered.save()
        recovered.storage.db.close()


def test_interrupted_save(tmp_path, monkeypatch):
    path = tmp_path / "model.json"
    model = NgramModel(categories=["spam"])
    model.save(path)
    before = path.read_bytes()

    def fail(*args):
        raise OSError("simulated disk failure")

    monkeypatch.setattr(os, "replace", fail)
    model.learn("new", "spam")
    with pytest.raises(OSError):
        model.save(path)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


class Session(FakeSession):
    fail_ban = False

    async def make_request(self, bot, method, timeout=None):
        await asyncio.sleep(0)
        if self.fail_ban and isinstance(method, BanChatMember):
            self.fail_ban = False
            raise TelegramBadRequest(method=method, message="simulated error")
        return await super().make_request(bot, method, timeout)


def app(tmp_path):
    b = build(Settings(bot_token="123456:test-only", database_path=":memory:",
                       model_path=str(tmp_path / "model.json")))
    b.bot.session = Session()
    b.svc.storage.mark_started(ADMIN.id)
    b.svc.model.set_weight("spamword", "spam", 1.0)
    return b


async def button(b, verb, uid="1", alert=1):
    cb = CallbackQuery(id=uid, from_user=ADMIN, chat_instance="test", data=f"m:{alert}:{verb}")
    await b.dp.feed_update(b.bot, upd(callback_query=cb))


def test_simultaneous_buttons(tmp_path):
    async def run():
        b = app(tmp_path)
        await b.dp.feed_update(b.bot, upd(message=msg(1, "spamword")))
        await asyncio.gather(button(b, "del"), button(b, "ban", "2"))
        assert b.svc.storage.feedback_count() == 1
        assert sum(isinstance(c, DeleteMessage) for c in b.bot.session.calls) == 1
    asyncio.run(run())


@pytest.mark.parametrize("auto", [True, False])
def test_retry_ban(tmp_path, auto):
    async def run():
        b = app(tmp_path)
        st = b.svc.storage
        b.bot.session.fail_ban = True
        if auto:
            b.svc.update_setting(GROUP.id, "spam", "auto", "80%")
        await b.dp.feed_update(b.bot, upd(message=msg(1, "spamword")))
        if not auto:
            await button(b, "ban")
        assert st.alert(1)["status"] == "open"
        assert st.alert(1)["bot_action"] == Action.ALERT.value
        assert st.db.execute("SELECT bot_action FROM predictions").fetchone()[0] == Action.ALERT.value
        assert st.feedback_count() == 0
        await button(b, "ban", "2")
        assert st.alert(1)["status"] == "ban"
        assert st.feedback_count() == 1
        assert sum(isinstance(c, DeleteMessage) for c in b.bot.session.calls) == 1
    asyncio.run(run())


def test_edit_rechecks_without_counting_again(tmp_path):
    async def run():
        b = app(tmp_path)
        st = b.svc.storage
        await b.dp.feed_update(b.bot, upd(message=msg(1, "hello")))
        await b.dp.feed_update(b.bot, upd(edited_message=msg(1, "spamword")))
        assert st.alert(1)["status"] == "open"
        await b.dp.feed_update(b.bot, upd(edited_message=msg(1, "hello")))
        await button(b, "del")
        assert st.alert(1)["status"] == "superseded"
        assert st.feedback_count() == 0
        assert not any(isinstance(c, DeleteMessage) for c in b.bot.session.calls)
        assert st.db.execute("SELECT messages FROM members WHERE user_id=?", (USER.id,)).fetchone()[0] == 1
    asyncio.run(run())


def test_failed_unban_can_be_retried(tmp_path, monkeypatch):
    async def run():
        b = app(tmp_path)
        b.svc.update_setting(GROUP.id, "spam", "auto", "80%")
        await b.dp.feed_update(b.bot, upd(message=msg(1, "spamword")))
        st = b.svc.storage
        original = b.bot.unban_chat_member

        async def fail(*args, **kwargs):
            from aiogram.methods import UnbanChatMember
            raise TelegramBadRequest(method=UnbanChatMember(chat_id=GROUP.id, user_id=USER.id),
                                     message="simulated error")

        monkeypatch.setattr(b.bot, "unban_chat_member", fail)
        await button(b, "undo")
        assert st.alert(1)["status"] == "open"
        assert st.feedback_count() == 0
        monkeypatch.setattr(b.bot, "unban_chat_member", original)
        await button(b, "undo", "2")
        assert st.alert(1)["status"] == "undo"
        assert st.feedback_count() == 1
    asyncio.run(run())


def test_duplicate_resolution_from_two_connections(tmp_path):
    db = tmp_path / "shared.sqlite3"
    first, second = Storage(db), Storage(db)
    ref = first.save_message(1, 2, 3, "user", "example")
    aid = first.create_alert(ref, "spam", .8, "alert")
    first.add_feedback(ref, 1, 4, "alert_confirm", "spam", 1, resolution=(aid, "del"))
    with pytest.raises(ValueError):
        second.add_feedback(ref, 1, 5, "not_violation", "ok", 1, resolution=(aid, "ok"))
    assert second.feedback_count() == 1
    assert second.alert(aid)["resolved_by"] == 4
    first.db.close()
    second.db.close()
