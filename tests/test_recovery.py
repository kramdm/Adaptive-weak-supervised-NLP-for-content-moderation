import asyncio
from pathlib import Path

from aiogram.methods import SendMessage
from aiogram.types import Chat
from modbot.bot import build
from modbot.config import Settings
from scripts.e2e_check import ADMIN, USER, GROUP, FakeSession, msg, upd


def test_restart_private_contact(tmp_path, monkeypatch):
    for key in ("BOT_TOKEN", "MODEL_PATH", "DATABASE_PATH", "BOT_ADMIN_IDS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("BOT_TOKEN", "123456:local-tests")
    env = tmp_path / ".env"
    env.write_text("DATABASE_PATH=data/test.sqlite3\nMODEL_PATH=models/test.json\n")
    cfg = Settings.from_env(env)
    assert Path(cfg.database_path) == tmp_path / "data/test.sqlite3"

    async def run():
        first = build(cfg)
        first.bot.session = FakeSession()
        for user in (ADMIN, USER):
            private = Chat(id=user.id, type="private")
            await first.dp.feed_update(first.bot, upd(message=msg(1, "привет", user, private)))
            assert first.svc.storage.has_started(user.id)
        first.svc.storage.db.close()
        monkeypatch.chdir(tmp_path / "data")
        new_cfg = Settings.from_env(env)
        assert new_cfg.database_path == cfg.database_path
        assert new_cfg.model_path == cfg.model_path
        second = build(new_cfg)
        second.bot.session = FakeSession()
        second.svc.model.set_weight("спам", "spam", 1.0)
        await second.dp.feed_update(second.bot, upd(message=msg(2, "спам", USER)))
        sent = [m.chat_id for m in second.bot.session.take() if isinstance(m, SendMessage) and m.reply_markup]
        assert sent == [ADMIN.id]
        await second.dp.feed_update(second.bot, upd(message=msg(3, "/status", ADMIN)))
        assert any(isinstance(m, SendMessage) and "в личке: 1" in m.text for m in second.bot.session.take())
        second.svc.storage.db.close()

    asyncio.run(run())
