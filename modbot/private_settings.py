"""Private moderation panel. Only category thresholds and actions are portable."""
import asyncio
import html
import io
import json
import secrets
import sqlite3
import time

from aiogram import F
from aiogram.exceptions import TelegramAPIError
from aiogram.filters import Command
from aiogram.types import BufferedInputFile, InlineKeyboardButton, InlineKeyboardMarkup

from .policy import Action, CategorySettings

LIMIT = 32768
ACTIONS = {"delete": Action.DELETE, "ban": Action.DELETE_BAN}


def encode(settings):
    return json.dumps({"version": 1, "categories": {
        name: {"alert": s.alert_threshold * 100,
               "auto": None if s.auto_threshold is None else s.auto_threshold * 100,
               "action": "ban" if s.auto_action == Action.DELETE_BAN else "delete"}
        for name, s in settings.items()
    }}, indent=2, allow_nan=False).encode()


def decode(raw, categories):
    def unique(items):
        result = dict(items)
        if len(result) != len(items):
            raise ValueError("Повторяющийся ключ.")
        return result

    def threshold(value):
        if type(value) not in (int, float) or not 0 < value <= 100 or value / 100 == 0:
            raise ValueError("Порог должен быть числом больше 0 и не больше 100.")
        return value / 100

    if len(raw) > LIMIT:
        raise ValueError("Максимальный размер файла 32 КиБ.")
    try:
        data = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique)
    except (UnicodeError, json.JSONDecodeError, RecursionError):
        raise ValueError("Нужен корректный JSON в UTF-8.") from None
    if (not isinstance(data, dict) or set(data) != {"version", "categories"}
            or type(data["version"]) is not int or data["version"] != 1):
        raise ValueError("Ожидаются version 1 и categories.")
    rows = data["categories"]
    if not isinstance(rows, dict) or set(rows) != set(categories):
        raise ValueError("Нужен полный набор категорий из шаблона.")
    result = {}
    for name in categories:
        row = rows[name]
        if not isinstance(row, dict) or set(row) != {"alert", "auto", "action"}:
            raise ValueError("Для каждой категории нужны alert, auto и action.")
        if row["action"] not in ("delete", "ban"):
            raise ValueError("Допустимые действия — delete и ban.")
        alert = threshold(row["alert"])
        auto = None if row["auto"] is None else threshold(row["auto"])
        if auto is not None and auto < alert:
            raise ValueError("Порог auto не может быть ниже alert.")
        result[name] = CategorySettings(alert, auto, ACTIONS[row["action"]])
    return result


def apply(store, uid, cid, before, after):
    db = store.db
    with db:
        db.execute("BEGIN IMMEDIATE")
        if store.settings(cid, list(before)) != before:
            return False
        db.executemany(
            "INSERT INTO chat_settings(chat_id,category,alert_threshold,auto_threshold,auto_action) "
            "VALUES (?,?,?,?,?) ON CONFLICT(chat_id,category) DO UPDATE SET "
            "alert_threshold=excluded.alert_threshold,auto_threshold=excluded.auto_threshold,"
            "auto_action=excluded.auto_action",
            [(cid, name, s.alert_threshold, s.auto_threshold, s.auto_action.value)
             for name, s in after.items()])
        db.execute("INSERT INTO audit_log(actor_id,chat_id,action,details,created_at) VALUES (?,?,?,?,?)",
                   (uid, cid, "settings_import", json.dumps({
                       "before": json.loads(encode(before)), "after": json.loads(encode(after))
                   }), time.time()))
    return True


def describe(settings):
    lines = []
    for name, s in settings.items():
        action = "удаление и бан" if s.auto_action == Action.DELETE_BAN else "удаление"
        auto = "выкл." if s.auto_threshold is None else f"от {s.auto_threshold * 100:.12g}%"
        lines.append(f"<b>{html.escape(name)}</b> · алерт от {s.alert_threshold * 100:.12g}%"
                     f" · авто {auto} ({action})")
    return "\n".join(lines)


def keyboard(*entries):
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text=label, callback_data="cfg:" + data)] for label, data in entries
    ])


def register(app):
    router, store = app.router, app.svc.storage
    selected, pending = {}, {}

    async def admins(cid):
        if cid >= 0 or not store.chat(cid):
            return []
        try:
            app._admins.pop(cid, None)
            return await app.admins(cid)
        except (TelegramAPIError, asyncio.TimeoutError):
            return []

    def title(cid):
        return f"{html.escape(store.chat(cid)['title'] or 'Группа')} · <code>{cid}</code>"

    async def panel(message, uid, cid, members):
        selected[uid] = cid
        pending.pop(uid, None)
        count = sum(store.has_started(u) for u in members)
        try:
            me = await app.bot.get_chat_member(cid, app.bot.id)
            rights = ", ".join(label + (" есть" if getattr(me, key, False) else " нет")
                               for key, label in [("can_delete_messages", "удаление"),
                                                  ("can_restrict_members", "бан")])
        except (TelegramAPIError, asyncio.TimeoutError):
            rights = "проверка недоступна"
        await message.answer(
            title(cid) + "\n" + describe(store.settings(cid, app.svc.categories))
            + f"\nАдминов с доступом в личке: {count}.\nПрава бота — {rights}.",
            reply_markup=keyboard(("Обновить", f"show:{cid}"), ("Выбрать группу", "list"),
                                  ("Скачать JSON", f"get:{cid}"), ("Загрузить JSON", f"load:{cid}")))

    async def groups(message, uid, page=0):
        selected.pop(uid, None)
        pending.pop(uid, None)
        available = []
        for row in store.db.execute("SELECT chat_id,title FROM chats WHERE chat_id<0 ORDER BY title,chat_id").fetchall():
            cid = row["chat_id"]
            members = await admins(cid)
            if uid in members:
                available.append((cid, row["title"] or "Группа", members))
        if not available:
            return await message.answer("Нет доступных групп. Проверь, что ты администратор, "
                                        "а бот добавлен в группу и уже видел в ней сообщения. Повтори /status.")
        if len(available) == 1:
            cid, _, members = available[0]
            return await panel(message, uid, cid, members)
        page = min(page, (len(available)-1)//8)
        keys = [(f"{name[:35]} · {cid}", f"show:{cid}") for cid, name, _ in available[page*8:page*8+8]]
        if page:
            keys.append(("Назад", f"list:{page-1}"))
        if (page+1)*8 < len(available):
            keys.append(("Дальше", f"list:{page+1}"))
        await message.answer("Выбери группу", reply_markup=keyboard(*keys))

    @router.message(Command("status", "settings"), F.chat.type == "private")
    async def status(message):
        await groups(message, message.chat.id)

    @router.callback_query(F.data.startswith("cfg:"), F.message.chat.type == "private")
    async def click(callback):
        uid, message = callback.from_user.id, callback.message
        if message.chat.id != uid:
            return await callback.answer("Нет доступа")
        await callback.answer()
        op, _, arg = callback.data[4:].partition(":")
        if op == "list":
            return await groups(message, uid, int(arg) if arg.isdigit() else 0)
        if op in ("yes", "no"):
            item = pending.get(uid)
            if not item or item[0] != arg:
                return await message.answer("Предпросмотр устарел. Открой /status.")
            _, deadline, cid, before, after = item
            if op == "no":
                pending.pop(uid)
                return await message.answer("Импорт отменён.")
            members = await admins(cid)
            if pending.get(uid) is not item:
                return await message.answer("Предпросмотр устарел.")
            pending.pop(uid)
            if uid not in members or time.monotonic() >= deadline or selected.get(uid) != cid:
                return await message.answer("Срок истёк или нет доступа. Повтори /status.")
            try:
                saved = apply(store, uid, cid, before, after)
            except sqlite3.Error:
                return await message.answer("Ошибка базы. Настройки не сохранены.")
            if not saved:
                return await message.answer("Настройки уже изменились. Проверь /status и загрузи файл заново.")
            await message.answer("Настройки применены для " + title(cid))
            return await panel(message, uid, cid, members)
        if not arg.removeprefix("-").isdigit() or not arg.startswith("-") or len(arg)>17:
            return
        cid = int(arg)
        members = await admins(cid)
        if uid not in members:
            return await message.answer("Нет доступа к группе. Проверь /status.")
        if op == "show":
            return await panel(message, uid, cid, members)
        if op == "get":
            file = BufferedInputFile(encode(store.settings(cid, app.svc.categories)), filename="settings.json")
            return await message.answer_document(file, caption=title(cid) + "\nПороги в процентах. "
                                                 "auto = null отключает автоматику. ban удаляет сообщение и блокирует автора.")
        if op == "load":
            selected[uid] = cid
            pending.pop(uid, None)
            await message.answer("Пришли файл .json до 32 КиБ для " + title(cid)
                                 + ". Сначала покажу изменения. Шаблон доступен по кнопке «Скачать JSON».")

    @router.message(F.chat.type == "private", F.document.file_name.lower().endswith(".json"))
    async def upload(message):
        uid = message.chat.id
        cid = selected.get(uid)
        pending.pop(uid, None)
        if not cid or uid not in await admins(cid):
            return await message.answer("Сначала выбери доступную группу через /status и пришли файл ещё раз.")
        if not 0 < (message.document.file_size or 0) <= LIMIT:
            return await message.answer("Нужен непустой файл до 32 КиБ.")
        buf = io.BytesIO()
        try:
            await app.bot.download(message.document.file_id, destination=buf, timeout=15)
            after = decode(buf.getvalue(), app.svc.categories)
        except ValueError as error:
            return await message.answer("Файл отклонён. " + html.escape(str(error)))
        except (TelegramAPIError, OSError):
            return await message.answer("Не удалось скачать файл. Попробуй ещё раз.")
        if selected.get(uid) != cid:
            return await message.answer("Группа изменилась. Повтори /status.")
        before = store.settings(cid, app.svc.categories)
        token = secrets.token_urlsafe(12)
        pending[uid] = token, time.monotonic()+300, cid, before, after
        await message.answer(title(cid) + "\n\nСейчас\n" + describe(before) + "\n\nПосле импорта\n"
                             + describe(after) + "\n\nПодтверждение действует 5 минут.",
                             reply_markup=keyboard(("Применить", "yes:"+token), ("Отмена", "no:"+token)))
