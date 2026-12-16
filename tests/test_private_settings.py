import asyncio
import pytest
from aiogram.methods import GetChatAdministrators, SendMessage, SendDocument
from aiogram.types import Chat, CallbackQuery, Document
from modbot.private_settings import apply, decode, encode
from modbot.storage import Storage
from modbot.bot import build
from modbot.config import Settings
from scripts.e2e_check import ADMIN, USER, GROUP, FakeSession, msg, upd

CATS = ["spam", "rude"]


def test_roundtrip_and_validation():
    store = Storage()
    initial = store.settings(-1, CATS)
    raw = encode(initial)
    assert decode(raw, CATS) == initial
    assert decode(raw.replace(b"70.0", b"1"), CATS)["spam"].alert_threshold == .01
    for bad in [b"[]", b"{", raw.replace(b"70.0", b"true"), raw.replace(b"70.0", b"NaN"),
                raw.replace(b"null", b"40"), raw.replace(b"ban", b"other"),
                raw.replace(b"rude", b"spam"), raw.replace(b'"version"', b'"chat_id":1,"version"')]:
        with pytest.raises(ValueError):
            decode(bad, CATS)


def test_atomic():
    import sqlite3
    store = Storage()
    before = store.settings(-1, CATS)
    after = decode(encode(before).replace(b"null", b"92"), CATS)
    store.db.execute("CREATE TRIGGER fail BEFORE INSERT ON audit_log BEGIN SELECT RAISE(ABORT,'fail'); END")
    with pytest.raises(sqlite3.Error):
        apply(store, 1, -1, before, after)
    assert store.settings(-1, CATS) == before
    store.db.execute("DROP TRIGGER fail")
    assert apply(store, 1, -1, before, after)
    assert not apply(store, 1, -1, before, after)


def test_private_panel(tmp_path, monkeypatch):
    class Session(FakeSession):
        revoked = False

        async def make_request(self, bot, method, timeout=None):
            if isinstance(method, GetChatAdministrators) and (self.revoked or method.chat_id == -2):
                return []
            if isinstance(method, SendDocument):
                self.calls.append(method)
                return True
            return await super().make_request(bot, method, timeout)

    async def run():
        app = build(Settings(bot_token="123456:fake", database_path=":memory:",
                             model_path=str(tmp_path / "test.json")))
        app.bot.session = session = Session()
        store = app.svc.storage
        cid = GROUP.id
        store.upsert_chat(cid, "A&B", None)
        store.upsert_chat(-2, "Secret", None)
        private = Chat(id=ADMIN.id, type="private")
        base = msg(1, "/status", ADMIN, private)

        async def feed(**kwargs):
            await app.dp.feed_update(app.bot, upd(**kwargs))
            return [c for c in session.take() if isinstance(c, (SendMessage, SendDocument))][-1]

        async def click(response, label):
            data = next(row[0].callback_data for row in response.reply_markup.inline_keyboard
                        if label in row[0].text)
            return await feed(callback_query=CallbackQuery(id="123", from_user=ADMIN,
                              chat_instance="1", message=base, data=data))

        panel = await feed(message=base)
        assert "A&amp;B" in panel.text and "Secret" not in panel.text
        export = await click(panel, "Скачать")
        raw = export.document.data.replace(b"null", b"90")
        async def download(self, file, destination, timeout):
            destination.write(raw)
        monkeypatch.setattr(type(app.bot), "download", download)
        doc = Document(file_id="a", file_unique_id="b", file_name="settings.json", file_size=len(raw))
        upload = base.model_copy(update={"text": None, "document": doc})
        preview = await feed(message=upload)
        assert "90%" in preview.text
        await click(preview, "Отмена")
        await click(preview, "Применить")
        preview = await feed(message=upload)
        session.revoked = True
        await click(preview, "Применить")
        assert store.settings(cid, CATS)["spam"].auto_threshold is None
        session.revoked = False
        store.upsert_chat(-3, "Other", None)
        listing = await feed(message=base)
        assert "Secret" not in str(listing.reply_markup)
        await click(listing, "Other")
        preview = await feed(message=upload)
        await click(preview, "Применить")
        await click(preview, "Применить")
        assert store.settings(-3, CATS)["spam"].auto_threshold == .9
        assert store.settings(cid, CATS)["spam"].auto_threshold is None
        assert store.db.execute("SELECT count(*) FROM audit_log WHERE action='settings_import'").fetchone()[0] == 1

    asyncio.run(run())
