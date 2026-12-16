"""Telegram bot (aiogram 3): alerts, admin buttons, reply commands, settings."""

from __future__ import annotations

import asyncio
import weakref
import html
import logging
import time
from pathlib import Path

from aiogram import Bot, Dispatcher, F, Router
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ChatMemberStatus, ChatType, ParseMode
from aiogram.exceptions import TelegramAPIError, TelegramForbiddenError
from aiogram.filters import Command, CommandObject, CommandStart
from aiogram.types import (
    CallbackQuery,
    ChatMemberUpdated,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)

from .classifier import NgramModel
from .config import Settings
from .emoji_review import review_reason
from .emoji_ocr import EmojiOCR
from .emoji_samples import make_samples
from .policy import Action, Decision
from .service import ACTION_NAMES, Assessment, ModerationService, cat_name
from .storage import Storage
from .why import RecentScores

log = logging.getLogger("modbot")


def emoji_contact(message: Message) -> bool:
    """Compatibility helper for callers expecting a boolean."""
    return bool(review_reason(message))


GROUPS = {ChatType.GROUP, ChatType.SUPERGROUP}
ADMIN_STATUSES = {ChatMemberStatus.ADMINISTRATOR, ChatMemberStatus.CREATOR}


class ModBot:
    def __init__(self, settings: Settings, service: ModerationService) -> None:
        self.settings = settings
        self.svc = service
        self.recent_scores = RecentScores()
        self.samples = make_samples(service.storage, settings.database_path)
        self.ocr = (EmojiOCR(service.storage, settings.ocr_model_path, settings.ocr_threshold)
                    if settings.emoji_ocr else None)
        self.bot = Bot(settings.bot_token, default=DefaultBotProperties(parse_mode=ParseMode.HTML))
        self.dp = Dispatcher()
        self.router = Router()
        self._admins: dict[int, tuple[float, list[int]]] = {}
        self._last_warning: dict[int, float] = {}
        self._locks = weakref.WeakValueDictionary()
        self._register()
        self.dp.include_router(self.router)

    # helpers -----------------------------------------------------------------
    async def admins(self, chat_id: int) -> list[int]:
        cached = self._admins.get(chat_id)
        if cached and time.time() - cached[0] < 300:
            return cached[1]
        members = await self.bot.get_chat_administrators(chat_id)
        ids = [m.user.id for m in members if not m.user.is_bot]
        self._admins[chat_id] = (time.time(), ids)
        return ids

    async def is_admin(self, chat_id: int, message: Message | None = None, user_id: int | None = None) -> bool:
        if message is not None:
            if message.sender_chat and message.sender_chat.id == chat_id:  # anonymous admin
                return True
            user_id = message.from_user.id if message.from_user else None
        return user_id is not None and user_id in await self.admins(chat_id)

    @staticmethod
    def link(chat, message_id: int) -> str | None:
        if chat.username:
            return f"https://t.me/{chat.username}/{message_id}"
        s = str(chat.id)
        return f"https://t.me/c/{s[4:]}/{message_id}" if s.startswith("-100") else None

    @staticmethod
    def user_name(message: Message) -> str:
        u = message.from_user
        if not u:
            return message.sender_chat.title if message.sender_chat else "неизвестно"
        name = u.full_name + (f" @{u.username}" if u.username else "")
        return f"{name} (id {u.id})"

    def keyboard(self, alert_id: int, auto: bool) -> InlineKeyboardMarkup:
        b = lambda text, verb: InlineKeyboardButton(text=text, callback_data=f"m:{alert_id}:{verb}")  # noqa: E731
        if auto:
            rows = [[b("Верно", "confirm"), b("Отменить", "undo")]]
        else:
            rows = [[b("Удалить", "del"), b("Удалить и забанить", "ban")], [b("Не нарушение", "ok")]]
        return InlineKeyboardMarkup(inline_keyboard=rows)

    async def send_alert(self, chat, a: Assessment, text: str, user_name: str, message_id: int, exclude: int | None = None) -> int:
        settings = self.svc.storage.settings(chat.id, self.svc.categories).get(a.decision.category or "")
        if settings is None:
            settings = next(iter(self.svc.storage.settings(chat.id, self.svc.categories).values()))
        body = self.svc.alert_text(a, chat.title or str(chat.id), self.link(chat, message_id), user_name, text, settings)
        kb = self.keyboard(a.alert_id, auto=a.decision.action in (Action.DELETE, Action.DELETE_BAN))
        # A persisted private contact is not proof of current admin rights.
        self._admins.pop(chat.id, None)
        targets = [uid for uid in await self.admins(chat.id) if uid != exclude and self.svc.storage.has_started(uid)]
        row = self.svc.storage.chat(chat.id)
        if row and row["admin_chat_id"]:
            targets.append(row["admin_chat_id"])
        sent = 0
        for t in targets:
            try:
                m = await self.bot.send_message(t, body, reply_markup=kb, disable_web_page_preview=True)
                self.svc.storage.add_delivery(a.alert_id, t, m.message_id)
                sent += 1
            except TelegramForbiddenError:
                if t > 0:
                    self.svc.storage._exec("UPDATE users SET started_bot=0 WHERE user_id=?", (t,))
                log.warning("Private delivery forbidden, alert=%s", a.alert_id)
            except TelegramAPIError as e:
                log.warning("alert to %s failed: %s", t, e)
        if not sent:
            log.warning("alert_undelivered id=%s targets=%d. Check private /start and /settings", a.alert_id, len(targets))
            self.svc.storage.audit(None, chat.id, "alert_undelivered", {"alert_id": a.alert_id, "targets": len(targets)})
            now = time.monotonic()
            if exclude is None and now - self._last_warning.get(chat.id, -3601) >= 3600:
                self._last_warning[chat.id] = now
                try:
                    await self.bot.send_message(chat.id, "Администраторы, уведомление не доставлено. "
                                                "Напишите боту в личку и проверьте /status в группе.")
                except TelegramAPIError:
                    log.warning("Unable to post delivery warning")
        return sent

    async def close_alert(self, alert_id: int, note: str) -> None:
        for d in self.svc.storage.deliveries(alert_id):
            try:
                await self.bot.edit_message_reply_markup(chat_id=d["to_chat_id"], message_id=d["to_message_id"], reply_markup=None)
                await self.bot.send_message(d["to_chat_id"], note, reply_to_message_id=d["to_message_id"])
            except TelegramAPIError as e:
                log.info("closing alert %s at %s: %s", alert_id, d["to_chat_id"], e)

    def message_lock(self, chat_id: int, message_id: int) -> asyncio.Lock:
        return self._locks.setdefault((chat_id, message_id), asyncio.Lock())

    async def act(self, chat_id: int, message_id: int, user_id: int | None, ban: bool,
                  alert_id: int | None = None) -> list[str]:
        """Delete (and ban); return a list of problems in plain words."""
        storage = self.svc.storage
        if ban and not user_id:
            return ["Не удалось определить автора для блокировки"]
        if alert_id is None or not storage.step_done(alert_id, "delete"):
            try:
                await self.bot.delete_message(chat_id, message_id)
            except TelegramAPIError as e:
                return [f"Не удалось удалить ({e.message})"]
            if alert_id is not None:
                storage.mark_step(alert_id, "delete")
        if ban and (alert_id is None or not storage.step_done(alert_id, "ban")):
            try:
                await self.bot.ban_chat_member(chat_id, user_id)
            except TelegramAPIError as e:
                return [f"Сообщение удалено, не удалось заблокировать ({e.message})"]
            if alert_id is not None:
                storage.mark_step(alert_id, "ban")
        return []

    async def tell_admin(self, message: Message, text: str) -> None:
        """Reply privately when possible, otherwise in the group."""
        uid = message.from_user.id if message.from_user else None
        if uid and self.svc.storage.has_started(uid) and not (message.sender_chat and message.sender_chat.id == message.chat.id):
            try:
                await self.bot.send_message(uid, text, disable_web_page_preview=True)
                return
            except TelegramAPIError:
                pass
        await message.answer(text, disable_web_page_preview=True)

    # handlers ----------------------------------------------------------------
    def _register(self) -> None:
        r = self.router

        @r.message.outer_middleware()
        async def remember_contact(handler, event, data):
            if (event.chat.type == ChatType.PRIVATE and event.from_user
                    and not event.from_user.is_bot and event.chat.id == event.from_user.id
                    and not self.svc.storage.has_started(event.from_user.id)):
                self.svc.storage.mark_started(event.from_user.id)
            return await handler(event, data)

        from .private_settings import register
        register(self)

        @r.message(CommandStart(), F.chat.type == ChatType.PRIVATE)
        async def start(message: Message) -> None:
            await message.answer(
                "Готово: сюда будут приходить алерты из групп, где вы админ и где есть этот бот.\n\n"
                "В группе ответьте на сообщение командой /spam, /rude, /del, /ban, /flag или /why. "
                "Управление группами и импорт JSON — /status или /settings здесь, в личке."
                + ("\n\nВы админ бота: /test текст, /patterns spam [фраза], /block rude фраза, /unblock rude фраза, /weight spam фраза 0.9, /save." if self.is_bot_admin(message) else "")
            )

        @r.my_chat_member(F.chat.type.in_(GROUPS))
        async def added(event: ChatMemberUpdated) -> None:
            chat = event.chat
            self.svc.storage.upsert_chat(chat.id, chat.title, chat.username)
            new = event.new_chat_member
            if new.status == ChatMemberStatus.ADMINISTRATOR:
                missing = [n for n, ok in (("удаление сообщений", getattr(new, "can_delete_messages", False)),
                                           ("блокировка участников", getattr(new, "can_restrict_members", False))) if not ok]
                note = "Не хватает прав: " + ", ".join(missing) + "." if missing else "Права в порядке."
                await self.bot.send_message(chat.id, "Бот модерации подключён. " + note +
                                            " Админы, нажмите /start в личке с ботом, чтобы получать алерты.")
            elif new.status == ChatMemberStatus.MEMBER:
                await self.bot.send_message(chat.id, "Бот модерации добавлен без прав админа. "
                                                     "Дайте ему права на удаление сообщений и блокировку участников.")

        @r.message(Command("status", "settings"), F.chat.type.in_(GROUPS))
        async def settings_cmd(message: Message, command: CommandObject) -> None:
            self._admins.pop(message.chat.id, None)  # refresh membership on explicit settings check
            if not await self.is_admin(message.chat.id, message):
                return
            self.svc.storage.upsert_chat(message.chat.id, message.chat.title, message.chat.username)
            args = (command.args or "").split()
            if command.command == "status":
                args = []
            if len(args) == 3:
                try:
                    self.svc.update_setting(message.chat.id, args[0], args[1], args[2])
                    self.svc.storage.audit(message.from_user.id if message.from_user else None, message.chat.id,
                                           "settings", {"args": args})
                except (ValueError, KeyError) as e:
                    await message.reply(f"Не понял: {html.escape(str(e))}")
                    return
            elif args:
                await message.reply("Формат: <code>/settings spam alert 60</code>")
                return
            recipients = sum(self.svc.storage.has_started(uid) for uid in await self.admins(message.chat.id))
            status = f"\nАдминов с доступом в личке: {recipients}."
            if message.from_user and not message.sender_chat and not self.svc.storage.has_started(message.from_user.id):
                status += "\nДля вашего аккаунта уведомления выключены. Нажмите /start в личке с ботом."
            if not recipients:
                status += "\nОткройте личку с ботом и нажмите /start. При выключенном автоудалении сообщения остаются в группе."
            try:
                me = await self.bot.get_chat_member(message.chat.id, self.bot.id)
                allowed = getattr(me, "can_delete_messages", False)
                status += "\nПраво удаления: " + ("есть" if allowed else "нет")
            except TelegramAPIError:
                status += "\nНе удалось проверить право удаления."
            await self.tell_admin(message, self.svc.settings_text(message.chat.id) + status)

        @r.message(Command("spam", "rude", "del", "ban", "flag", "why"), F.chat.type.in_(GROUPS))
        async def reply_cmd(message: Message, command: CommandObject) -> None:
            chat = message.chat
            if not await self.is_admin(chat.id, message):
                return
            target = message.reply_to_message
            try:
                await message.delete()
            except TelegramAPIError:
                pass
            if not target:
                await self.tell_admin(message, f"/{command.command} нужно отправить ответом на сообщение.")
                return
            text = target.text or target.caption or ""
            self.svc.storage.upsert_chat(chat.id, chat.title, chat.username)
            author_id = target.from_user.id if target.from_user else None
            key = (chat.id, target.message_id)
            recent = self.recent_scores.get(key, text)
            prior = self.svc.storage.find_message(*key)
            context = None
            if recent:
                context = recent[0]
            elif prior and prior["text"] == text:
                context = tuple(filter(None, prior["context"].split(",")))
            cmd = command.command
            if cmd == "why":
                if recent:
                    report = "<b>Исходная оценка</b>\n" + recent[1]
                else:
                    pred = self.svc.model.predict(text, chat.id, context or ())
                    note = "с сохранённым контекстом" if context else "без данных об участнике"
                    report = f"<b>Пересчёт текущей моделью ({note})</b>\n" + self.svc.explanation(pred, k=5)
                await self.tell_admin(message, report + "\nВклад признаков указан до нормализации.")
                return
            ref = self.svc.storage.save_message(chat.id, target.message_id, author_id,
                                                self.user_name(target), text, context or ())
            admin_id = message.from_user.id if message.from_user else None
            if cmd == "flag":
                pred = self.svc.model.predict(text, chat.id, context or ())
                top = pred.top
                a = Assessment(pred, Decision(Action.ALERT, top.category if top else None, top.score if top else 0.0), ref)
                a.alert_id = self.svc.storage.create_alert(ref, a.decision.category, a.decision.score, "flag")
                n = await self.send_alert(chat, a, text, self.user_name(target), target.message_id, exclude=admin_id)
                await self.tell_admin(message, f"Отправил на решение другим админам ({n}).")
                return

            category = {"spam": "spam", "rude": "rude"}.get(cmd) or (command.args or "").strip() or self.svc.guess_category(text, chat.id)
            problems = await self.act(chat.id, target.message_id, author_id, ban=(cmd == "ban"))
            label = None if problems else self.svc.feedback(ref, chat.id, admin_id, "reply_command", category)
            self.svc.storage.audit(admin_id, chat.id, f"cmd_{cmd}", {"message_ref": ref, "label": label, "problems": problems})
            if problems:
                await self.tell_admin(message, "Метка не записана. " + "; ".join(problems) + ".")

        @r.message(F.chat.type.in_(GROUPS), F.new_chat_members)
        async def on_join(message: Message) -> None:
            for u in message.new_chat_members:
                if not u.is_bot:
                    self.svc.storage.member_joined(message.chat.id, u.id)

        @r.message(F.chat.type.in_(GROUPS), F.text | F.caption)
        async def on_message(message: Message) -> None:
            async with self.message_lock(message.chat.id, message.message_id):
                await moderate(message, edited=False)

        @r.edited_message(F.chat.type.in_(GROUPS))
        async def on_edit(message: Message) -> None:
            async with self.message_lock(message.chat.id, message.message_id):
                await moderate(message, edited=True)

        async def moderate(message: Message, *, edited: bool) -> None:
            text = message.text or message.caption or ""
            context = ()
            if edited:
                storage = self.svc.storage
                previous = storage.find_message(message.chat.id, message.message_id)
                context = self.recent_scores.context((message.chat.id, message.message_id))
                if previous:
                    storage.supersede(message.chat.id, message.message_id)
                    context = tuple(filter(None, previous["context"].split(",")))
                    storage.save_message(message.chat.id, message.message_id, previous["user_id"],
                                         previous["user_name"], text, context)
            reason = review_reason(message)
            opaque = any(e.type == "custom_emoji" for e in (message.entities or message.caption_entities or ()))
            if not text or (not edited and text.startswith("/") and not reason and not opaque):
                log.info("moderation skipped: command or empty")
                return
            chat = message.chat
            if not self.settings.moderate_admins:
                try:
                    if await self.is_admin(chat.id, message):
                        log.info("moderation skipped: admin")
                        return
                except TelegramAPIError:
                    pass
            if not self.svc.storage.chat(chat.id):
                self.svc.storage.upsert_chat(chat.id, chat.title, chat.username)
            author_id = message.from_user.id if message.from_user else None
            if author_id and not edited:
                context = self.svc.storage.member_context(chat.id, author_id)
            ocr_text = await self.ocr.decode(self.bot, message) if self.ocr and opaque else None
            a = self.svc.assess(
                chat.id, message.message_id, author_id, self.user_name(message), text, context,
                review_emoji=reason, opaque_emoji=opaque, ocr_text=ocr_text,
            )
            if self.samples and a.alert_id and a.decision.category == "spam" and opaque:
                try:
                    self.samples.remember(a.alert_id, message)
                except Exception as exc:
                    log.warning("Sample queue unavailable (%s)", type(exc).__name__)
            self.recent_scores.remember(
                (chat.id, message.message_id), text, context,
                self.svc.explanation(a.prediction, k=5))
            d = a.decision
            log.info("moderation category=%s score=%.3f action=%s alert=%s",
                     d.category, d.score, d.action.value, a.alert_id)
            if d.action == Action.NONE:
                return
            if d.action in (Action.DELETE, Action.DELETE_BAN):
                problems = await self.act(chat.id, message.message_id, author_id, ban=d.action == Action.DELETE_BAN, alert_id=a.alert_id)
                self.svc.storage.audit(None, chat.id, f"auto_{d.action.value}", {"alert_id": a.alert_id, "problems": problems})
                if problems:
                    log.warning("Auto action failed alert=%s: %s", a.alert_id, problems)
                    d.action = Action.ALERT
                    self.svc.storage.record_fallback(a.alert_id, a.message_ref, d.action.value)
                    a.action_error = "; ".join(problems)
            delivered = await self.send_alert(chat, a, text, self.user_name(message), message.message_id)
            log.info("alert=%s delivered=%d", a.alert_id, delivered)

        @r.callback_query(F.data.startswith("m:"))
        async def on_button(cq: CallbackQuery) -> None:
            parts = cq.data.split(":")
            if len(parts) != 3 or not parts[1].isascii() or not parts[1].isdigit() or len(parts[1]) > 18:
                await cq.answer("Некорректная кнопка", show_alert=True)
                return
            _, alert_id, verb = parts
            alert = self.svc.storage.alert(int(alert_id))
            msg = self.svc.storage.message(alert["message_ref"]) if alert else None
            if not alert or not msg:
                await cq.answer("Алерт не найден", show_alert=True)
                return
            chat_id = msg["chat_id"]
            self._admins.pop(chat_id, None)
            if not await self.is_admin(chat_id, user_id=cq.from_user.id):
                await cq.answer("Это могут решать только админы этого чата", show_alert=True)
                return
            async with self.message_lock(chat_id, msg["message_id"]):
                await handle_button(cq, int(alert_id), verb)

        async def handle_button(cq: CallbackQuery, alert_id: int, verb: str) -> None:
            storage = self.svc.storage
            alert = storage.alert(alert_id)
            if not alert or alert["status"] != "open":
                await cq.answer("Уже решено или сообщение изменено", show_alert=True)
                return
            msg = storage.message(alert["message_ref"])
            chat_id = msg["chat_id"]
            auto = alert["bot_action"] in (Action.DELETE.value, Action.DELETE_BAN.value)
            allowed = {"confirm", "undo"} if auto else {"del", "ban", "ok"}
            if verb not in allowed:
                await cq.answer("Кнопка недоступна", show_alert=True)
                return
            signal, category = "alert_confirm", alert["category"]
            who = html.escape(cq.from_user.full_name)
            problems: list[str] = []
            if verb in ("del", "ban"):
                problems = await self.act(chat_id, msg["message_id"], msg["user_id"], ban=verb == "ban", alert_id=alert_id)
                note = f"{who}: {'удалено и забанено' if verb == 'ban' else 'удалено'} как {cat_name(alert['category']).lower()}."
            elif verb == "ok":
                signal, category = "not_violation", None
                note = f"{who}: не нарушение. Модель это учтёт."
            elif verb == "confirm":
                note = f"{who}: авто-действие подтверждено."
            elif verb == "undo":
                if alert["bot_action"] == Action.DELETE_BAN.value and msg["user_id"]:
                    try:
                        await self.bot.unban_chat_member(chat_id, msg["user_id"], only_if_banned=True)
                    except TelegramAPIError as e:
                        problems.append(f"не удалось разбанить ({e.message})")
                signal, category = "undo_auto", None
                note = f"{who}: решение отменено. Удалённое сообщение Telegram вернуть не даёт."
                if alert["bot_action"] == Action.DELETE_BAN.value and msg["user_id"]:
                    note += " Автор разбанен."
            storage.audit(cq.from_user.id, chat_id, f"button_{verb}", {"alert_id": alert_id, "problems": problems})
            if problems:
                await cq.answer(("; ".join(problems) + ". Повтори действие.")[:190], show_alert=True)
                return
            self.svc.feedback(msg["id"], chat_id, cq.from_user.id, signal, category, resolution=(alert_id, verb))
            if self.samples:
                self.samples.wake(self.bot)
            await cq.answer("Готово")
            await self.close_alert(alert["id"], note)

        # bot admin commands (private chat) ------------------------------------
        @r.message(Command("test"), F.chat.type == ChatType.PRIVATE)
        async def test_cmd(message: Message, command: CommandObject) -> None:
            if not self.is_bot_admin(message):
                return
            pred = self.svc.model.predict(command.args or "")
            result = self.svc.explanation(pred, k=8, show_all=True)
            await message.answer(result)

        @r.message(Command("patterns"), F.chat.type == ChatType.PRIVATE)
        async def patterns_cmd(message: Message, command: CommandObject) -> None:
            if not self.is_bot_admin(message):
                return
            args = (command.args or "").split(maxsplit=1)
            if not args:
                await message.answer("Формат: /patterns spam [фраза]")
                return
            rows = self.svc.model.patterns(args[0], limit=30, contains=args[1] if len(args) > 1 else None)
            await message.answer("\n".join(f"<code>{html.escape(r['ngram'])}</code> {r['weight']}" for r in rows) or "Пусто")

        @r.message(Command("block", "unblock", "weight"), F.chat.type == ChatType.PRIVATE)
        async def amend_cmd(message: Message, command: CommandObject) -> None:
            if not self.is_bot_admin(message):
                return
            args = (command.args or "").split()
            usage = {
                "block": "/block rude поеду — N-грамма больше не считается признаком категории",
                "unblock": "/unblock rude поеду — вернуть выученный вес",
                "weight": "/weight spam казино 0.9 — задать вес вручную (0..1)",
            }[command.command]
            need = 3 if command.command == "weight" else 2
            if len(args) < need or args[0] not in self.svc.model.categories:
                cats = ", ".join(self.svc.model.categories)
                await message.answer(f"Формат: {usage}\nКатегории: {cats}")
                return
            cat = args[0]
            try:
                if command.command == "weight":
                    w = float(args[-1].replace(",", "."))
                    if not 0 <= w <= 1:
                        raise ValueError
                    phrase = " ".join(args[1:-1])
                    self.svc.model.set_weight(phrase, cat, w)
                else:
                    phrase = " ".join(args[1:])
                    getattr(self.svc.model, command.command)(phrase, cat)
            except ValueError:
                await message.answer(f"Формат: {usage}")
                return
            key = " ".join(self.svc.model._key(phrase))
            self.svc.storage.audit(message.from_user.id, None, f"model_{command.command}", {"ngram": key, "category": cat})
            self.svc.save()
            done = {"block": "заблокирована", "unblock": "разблокирована", "weight": "получила ручной вес"}[command.command]
            await message.answer(f"N-грамма <code>{html.escape(key)}</code> в категории {cat} {done}. Модель сохранена.")

        @r.message(Command("save"), F.chat.type == ChatType.PRIVATE)
        async def save_cmd(message: Message) -> None:
            if self.is_bot_admin(message):
                self.svc.save()
                await message.answer("Модель сохранена.")

        @r.message(F.chat.type == ChatType.PRIVATE)
        async def contact_ready(message: Message) -> None:
            await message.answer("Связь установлена. Для проверки уведомлений отправьте /status в группе.")

    def is_bot_admin(self, message: Message) -> bool:
        return bool(message.from_user and message.from_user.id in self.settings.bot_admin_ids)

    async def run(self) -> None:
        if self.samples:
            self.samples.wake(self.bot)
        try:
            await self.dp.start_polling(self.bot, allowed_updates=self.dp.resolve_used_update_types())
        finally:
            self.svc.save()


def build(settings: Settings) -> ModBot:
    path = Path(settings.model_path)
    if settings.database_path != ":memory:":
        log.info("SQLite=%s model=%s", Path(settings.database_path).resolve(), path.resolve())
    source = path
    if not path.exists() and path.name == "model.json" and path.with_name("model_start.json").exists():
        source = path.with_name("model_start.json")
        log.info("Using initial weights from %s", source)
    if not source.exists():
        log.warning("Starting without trained model: %s", path.resolve())
    model = (
        NgramModel.load(source) if source.exists()
        else NgramModel(categories=settings.categories, lemmatize=True, char_n=4, min_count=3, global_smoothing=3)
    )
    for c in settings.categories:
        model.add_category(c)
    service = ModerationService(model, Storage(settings.database_path), str(path), settings.save_every)
    return ModBot(settings, service)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    asyncio.run(build(Settings.from_env()).run())
