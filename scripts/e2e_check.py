"""End-to-end check of the bot WITHOUT Telegram.

Feeds fake Telegram updates through the real handlers (aiogram dispatcher) with
a fake network session that records every API call. Uses the real starting
model (models/model_start.json) and a throwaway in-memory database, so nothing on
disk changes. Run it before the demo:

    python scripts/e2e_check.py
"""

from __future__ import annotations

import asyncio
import datetime as dt
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from aiogram.client.session.base import BaseSession  # noqa: E402
from aiogram.methods import (  # noqa: E402
    AnswerCallbackQuery, BanChatMember, DeleteMessage, EditMessageReplyMarkup,
    GetChatMember, GetChatAdministrators, SendMessage, UnbanChatMember,
)
from aiogram.types import CallbackQuery, Chat, ChatMemberOwner, Message, Update, User  # noqa: E402

from modbot.bot import build  # noqa: E402
from modbot.config import Settings  # noqa: E402

GROUP = Chat(id=-1001234567890, type="supergroup", title="Тестовая группа")
ADMIN = User(id=111, is_bot=False, first_name="Админ")
USER = User(id=222, is_bot=False, first_name="Участник", username="someone")
NOW = dt.datetime.now(dt.timezone.utc)


class FakeSession(BaseSession):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list = []
        self._mid = 1000

    async def make_request(self, bot, method, timeout=None):
        self.calls.append(method)
        if isinstance(method, GetChatMember):
            from types import SimpleNamespace
            return SimpleNamespace(can_delete_messages=True)
        if isinstance(method, GetChatAdministrators):
            return [ChatMemberOwner(user=ADMIN, is_anonymous=False)]
        if isinstance(method, SendMessage):
            self._mid += 1
            return Message(message_id=self._mid, date=NOW, chat=Chat(id=method.chat_id, type="private"),
                           text=method.text, reply_markup=method.reply_markup)
        if isinstance(method, (DeleteMessage, BanChatMember, UnbanChatMember, EditMessageReplyMarkup, AnswerCallbackQuery)):
            return True
        raise NotImplementedError(type(method).__name__)

    async def stream_content(self, *a, **kw):  # pragma: no cover
        raise NotImplementedError

    async def close(self) -> None:
        pass

    def take(self) -> list:
        out, self.calls = self.calls, []
        return out


_uid = 0


def upd(**kw) -> Update:
    global _uid
    _uid += 1
    return Update(update_id=_uid, **kw)


def msg(mid: int, text: str, user: User = USER, chat: Chat = GROUP, reply_to: Message | None = None) -> Message:
    return Message(message_id=mid, date=NOW, chat=chat, from_user=user, text=text, reply_to_message=reply_to)


async def main() -> int:
    settings = Settings(bot_token="123456:TEST-token-not-real", bot_admin_ids={ADMIN.id},
                        database_path=":memory:", model_path=str(ROOT / "models" / "model_start.json"))
    mb = build(settings)
    mb.svc.save_path = None  # never overwrite the real model from this check
    session = FakeSession()
    mb.bot.session = session
    feed = lambda u: mb.dp.feed_update(mb.bot, u)  # noqa: E731
    failures = 0

    def check(name: str, ok: bool, detail: str = "") -> None:
        nonlocal failures
        failures += not ok
        print(f"[{'OK' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))

    def alerts(calls) -> list[SendMessage]:
        return [c for c in calls if isinstance(c, SendMessage) and c.chat_id == ADMIN.id and c.reply_markup]

    await feed(upd(message=msg(900, "/settings", ADMIN)))
    check("Диагностика до /start", any(isinstance(c, SendMessage) and "в личке: 0" in c.text
                                        and "Право удаления: есть" in c.text for c in session.take()))
    private = Chat(id=ADMIN.id, type="private")
    sample = "Ты тупой дебил, иди отсюда"
    await feed(upd(message=msg(902, sample)))
    pending = session.take()
    check("До /start нет ни доставки, ни удаления", not alerts(pending)
          and not any(isinstance(c, DeleteMessage) for c in pending)
          and mb.svc.storage.db.execute("SELECT action FROM audit_log ORDER BY id DESC LIMIT 1").fetchone()[0] == "alert_undelivered")
    await feed(upd(message=msg(901, "/test тест", ADMIN, private)))
    session.take()
    await feed(upd(message=msg(903, sample)))
    check("/test восстанавливает доставку без /start", bool(alerts(session.take())))
    # 1. admin presses /start in private chat
    await feed(upd(message=msg(1, "/start", ADMIN, Chat(id=ADMIN.id, type="private"))))
    check("/start в личке", any(isinstance(c, SendMessage) for c in session.take()))

    # 2. messages in the group
    cases = [
        (10, "Ты тупой дебил, иди отсюда", True, "грубость"),
        (11, "Заработок от 5000 в день без вложений, пиши в лс", True, "спам"),
        (12, "3apa6oToK 6e3 BJlo}|{eHuu, nuwu B Jlc", True, "замаскированный спам"),
        (13, "Ссылка на лекцию https://example.org/lec1", False, "обычное сообщение со ссылкой"),
        (14, "Всем привет, когда следующий семинар?", False, "обычное сообщение"),
    ]
    alert_ids = {}
    for mid, text, expect, label in cases:
        await feed(upd(message=msg(mid, text)))
        sent = alerts(session.take())
        top = mb.svc.model.predict(text, GROUP.id).top
        check(f"{label}: {'алерт' if expect else 'без алерта'}", bool(sent) == expect,
              f"{top.category} {round(100 * top.score)}%")
        if sent:
            alert_ids[mid] = sent[0].reply_markup.inline_keyboard[0][0].callback_data.split(":")[1]
            if mid == 12:
                check("в алерте есть расшифровка", "Расшифровка" in sent[0].text)

    # 3. admin presses "Удалить" on the rude message alert
    await feed(upd(callback_query=CallbackQuery(id="c1", from_user=ADMIN, chat_instance="x",
                                                data=f"m:{alert_ids[10]}:del")))
    calls = session.take()
    check("кнопка «Удалить» удаляет сообщение", any(isinstance(c, DeleteMessage) and c.message_id == 10 for c in calls))
    check("решение записано в обучение", mb.svc.storage.feedback_count() == 1)

    # 4. non-admin cannot press buttons
    await feed(upd(callback_query=CallbackQuery(id="c2", from_user=USER, chat_instance="x",
                                                data=f"m:{alert_ids[11]}:ban")))
    calls = session.take()
    check("не-админ не может нажимать кнопки", not any(isinstance(c, (DeleteMessage, BanChatMember)) for c in calls))

    # 5. "Удалить и забанить" on spam
    await feed(upd(callback_query=CallbackQuery(id="c3", from_user=ADMIN, chat_instance="x",
                                                data=f"m:{alert_ids[11]}:ban")))
    calls = session.take()
    check("кнопка «Удалить и забанить»", any(isinstance(c, BanChatMember) and c.user_id == USER.id for c in calls))

    # 6. "Не нарушение" lowers the score of a similar message
    text = "Пиши в лс, скину конспект"
    before = mb.svc.model.predict(text, GROUP.id).scores["spam"].score
    for i in range(3):
        ref = mb.svc.storage.save_message(GROUP.id, 20 + i, USER.id, "u", text)
        aid = mb.svc.storage.create_alert(ref, "spam", before, "alert")
        await feed(upd(callback_query=CallbackQuery(id=f"ok{i}", from_user=ADMIN, chat_instance="x",
                                                    data=f"m:{aid}:ok")))
    session.take()
    after = mb.svc.model.predict(text, GROUP.id).scores["spam"].score
    check("«Не нарушение» снижает скор похожего сообщения", after < before,
          f"{round(100 * before)}% → {round(100 * after)}%")

    # 7. reply command /spam by admin teaches a new pattern
    new = "Купите курс по похудению за 990 рублей"
    before = mb.svc.model.predict(new, GROUP.id).scores["spam"].score
    target = msg(30, new)
    await feed(upd(message=msg(31, "/spam", ADMIN, reply_to=target)))
    calls = session.take()
    after = mb.svc.model.predict(new, GROUP.id).scores["spam"].score
    check("/spam ответом удаляет сообщение и команду",
          {c.message_id for c in calls if isinstance(c, DeleteMessage)} == {30, 31})
    check("/spam учит модель", after > before, f"{round(100 * before)}% → {round(100 * after)}%")

    # 8. thresholds
    await feed(upd(message=msg(40, "/settings rude auto 80", ADMIN)))
    session.take()
    s = mb.svc.storage.settings(GROUP.id, mb.svc.categories)["rude"]
    check("/settings меняет авто-порог", s.auto_threshold == 0.8)
    await feed(upd(message=msg(41, "Ты тупой дебил, заткнись")))
    calls = session.take()
    check("выше авто-порога бот удаляет сам и шлёт алерт с «Отменить»",
          any(isinstance(c, DeleteMessage) and c.message_id == 41 for c in calls)
          and any(b.text == "Отменить" for a in alerts(calls) for row in a.reply_markup.inline_keyboard for b in row))
    await feed(upd(message=msg(42, "/settings spam alert 60", USER)))
    check("не-админ не может менять пороги",
          mb.svc.storage.settings(GROUP.id, mb.svc.categories)["spam"].alert_threshold == 0.7)
    session.take()

    print(f"\n{'Все проверки прошли' if not failures else f'Провалено проверок: {failures}'}")
    return failures


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
