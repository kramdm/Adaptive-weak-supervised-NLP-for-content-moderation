"""Telegram bot (aiogram 3): alerts, admin buttons, reply commands, settings."""

from __future__ import annotations

import asyncio
import html
import logging
import time
from pathlib import Path

from aiogram import Bot, Dispatcher, F, Router
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ChatMemberStatus, ChatType, ParseMode
from aiogram.exceptions import TelegramAPIError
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
from .policy import Action, Decision
from .service import ACTION_NAMES, Assessment, ModerationService, cat_name
from .storage import Storage

log = logging.getLogger("modbot")
GROUPS = {ChatType.GROUP, ChatType.SUPERGROUP}
ADMIN_STATUSES = {ChatMemberStatus.ADMINISTRATOR, ChatMemberStatus.CREATOR}


class ModBot:
    def __init__(self, settings: Settings, service: ModerationService) -> None:
        self.settings = settings
        self.svc = service
        self.bot = Bot(settings.bot_token, default=DefaultBotProperties(parse_mode=ParseMode.HTML))
        self.dp = Dispatcher()
        self.router = Router()
        self._admins: dict[int, tuple[float, list[int]]] = {}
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
            except TelegramAPIError as e:
                log.warning("alert to %s failed: %s", t, e)
        if not sent:
            self.svc.storage.audit(None, chat.id, "alert_undelivered", {"alert_id": a.alert_id})
        return sent

    async def close_alert(self, alert_id: int, note: str) -> None:
        for d in self.svc.storage.deliveries(alert_id):
            try:
                await self.bot.edit_message_reply_markup(chat_id=d["to_chat_id"], message_id=d["to_message_id"], reply_markup=None)
                await self.bot.send_message(d["to_chat_id"], note, reply_to_message_id=d["to_message_id"])
            except TelegramAPIError as e:
                log.info("closing alert %s at %s: %s", alert_id, d["to_chat_id"], e)

    async def act(self, chat_id: int, message_id: int, user_id: int | None, ban: bool) -> list[str]:
        """Delete (and ban); return a list of problems in plain words."""
        problems = []
        try:
            await self.bot.delete_message(chat_id, message_id)
        except TelegramAPIError as e:
            problems.append(f"не удалось удалить ({e.message})")
        if ban and user_id:
            try:
                await self.bot.ban_chat_member(chat_id, user_id)
            except TelegramAPIError as e:
                problems.append(f"не удалось забанить ({e.message})")
        return problems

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

        @r.message(CommandStart(), F.chat.type == ChatType.PRIVATE)
        async def start(message: Message) -> None:
            self.svc.storage.mark_started(message.from_user.id)
            await message.answer(
                "Готово: сюда будут приходить алерты из групп, где вы админ и где есть этот бот.\n\n"
                "В группе ответьте на сообщение командой /spam, /rude, /del, /ban, /flag или /why. "
                "Пороги: /settings в группе."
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

        @r.message(Command("settings"), F.chat.type.in_(GROUPS))
        async def settings_cmd(message: Message, command: CommandObject) -> None:
            if not await self.is_admin(message.chat.id, message):
                return
            self.svc.storage.upsert_chat(message.chat.id, message.chat.title, message.chat.username)
            args = (command.args or "").split()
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
            await self.tell_admin(message, self.svc.settings_text(message.chat.id))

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
            ref = self.svc.storage.save_message(chat.id, target.message_id, author_id, self.user_name(target), text)
            admin_id = message.from_user.id if message.from_user else None
            cmd = command.command

            if cmd == "why":
                pred = self.svc.model.predict(text, chat.id)
                await self.tell_admin(message, "<b>Почему такой скор</b>\n" + self.svc.explanation(pred, k=5))
                return
            if cmd == "flag":
                pred = self.svc.model.predict(text, chat.id)
                top = pred.top
                a = Assessment(pred, Decision(Action.ALERT, top.category if top else None, top.score if top else 0.0), ref)
                a.alert_id = self.svc.storage.create_alert(ref, a.decision.category, a.decision.score, "flag")
                n = await self.send_alert(chat, a, text, self.user_name(target), target.message_id, exclude=admin_id)
                await self.tell_admin(message, f"Отправил на решение другим админам ({n}).")
                return

            category = {"spam": "spam", "rude": "rude"}.get(cmd) or (command.args or "").strip() or self.svc.guess_category(text, chat.id)
            problems = await self.act(chat.id, target.message_id, author_id, ban=(cmd == "ban"))
            label = self.svc.feedback(ref, chat.id, admin_id, "reply_command", category)
            self.svc.storage.audit(admin_id, chat.id, f"cmd_{cmd}", {"message_ref": ref, "label": label, "problems": problems})
            if problems:
                await self.tell_admin(message, "Метку записал (" + cat_name(label) + "), но " + "; ".join(problems) + ".")

        @r.message(F.chat.type.in_(GROUPS), F.new_chat_members)
        async def on_join(message: Message) -> None:
            for u in message.new_chat_members:
                if not u.is_bot:
                    self.svc.storage.member_joined(message.chat.id, u.id)

        @r.message(F.chat.type.in_(GROUPS), F.text | F.caption)
        async def on_message(message: Message) -> None:
            text = message.text or message.caption or ""
            if text.startswith("/"):
                return
            chat = message.chat
            if not self.settings.moderate_admins:
                try:
                    if await self.is_admin(chat.id, message):
                        return
                except TelegramAPIError:
                    pass
            if not self.svc.storage.chat(chat.id):
                self.svc.storage.upsert_chat(chat.id, chat.title, chat.username)
            author_id = message.from_user.id if message.from_user else None
            context = self.svc.storage.member_context(chat.id, author_id) if author_id else ()
            a = self.svc.assess(chat.id, message.message_id, author_id, self.user_name(message), text, context)
            d = a.decision
            if d.action == Action.NONE:
                return
            if d.action in (Action.DELETE, Action.DELETE_BAN):
                problems = await self.act(chat.id, message.message_id, author_id, ban=d.action == Action.DELETE_BAN)
                self.svc.storage.audit(None, chat.id, f"auto_{d.action.value}", {"alert_id": a.alert_id, "problems": problems})
                if problems:
                    d.action = Action.ALERT  # could not act: fall back to a plain alert
            await self.send_alert(chat, a, text, self.user_name(message), message.message_id)

        @r.callback_query(F.data.startswith("m:"))
        async def on_button(cq: CallbackQuery) -> None:
            _, alert_id, verb = cq.data.split(":")
            alert = self.svc.storage.alert(int(alert_id))
            msg = self.svc.storage.message(alert["message_ref"]) if alert else None
            if not alert or not msg:
                await cq.answer("Алерт не найден", show_alert=True)
                return
            chat_id = msg["chat_id"]
            if not await self.is_admin(chat_id, user_id=cq.from_user.id):
                await cq.answer("Это могут решать только админы этого чата", show_alert=True)
                return
            if alert["status"] != "open":
                await cq.answer("Уже решено", show_alert=True)
                return
            who = html.escape(cq.from_user.full_name)
            problems: list[str] = []
            if verb in ("del", "ban"):
                problems = await self.act(chat_id, msg["message_id"], msg["user_id"], ban=verb == "ban")
                self.svc.feedback(msg["id"], chat_id, cq.from_user.id, "alert_confirm", alert["category"])
                note = f"{who}: {'удалено и забанено' if verb == 'ban' else 'удалено'} как {cat_name(alert['category']).lower()}."
            elif verb == "ok":
                self.svc.feedback(msg["id"], chat_id, cq.from_user.id, "not_violation", None)
                note = f"{who}: не нарушение. Модель это учтёт."
            elif verb == "confirm":
                self.svc.feedback(msg["id"], chat_id, cq.from_user.id, "alert_confirm", alert["category"])
                note = f"{who}: авто-действие подтверждено."
            elif verb == "undo":
                if alert["bot_action"] == Action.DELETE_BAN.value and msg["user_id"]:
                    try:
                        await self.bot.unban_chat_member(chat_id, msg["user_id"], only_if_banned=True)
                    except TelegramAPIError as e:
                        problems.append(f"не удалось разбанить ({e.message})")
                self.svc.feedback(msg["id"], chat_id, cq.from_user.id, "undo_auto", None)
                note = f"{who}: авто-действие отменено, автор разбанен. Удалённое сообщение Telegram вернуть не даёт."
            else:
                await cq.answer()
                return
            if problems:
                note += " Но " + "; ".join(problems) + "."
            self.svc.storage.resolve_alert(alert["id"], verb, cq.from_user.id)
            self.svc.storage.audit(cq.from_user.id, chat_id, f"button_{verb}", {"alert_id": alert["id"], "problems": problems})
            await cq.answer("Готово")
            await self.close_alert(alert["id"], note)

        # bot admin commands (private chat) ------------------------------------
        @r.message(Command("test"), F.chat.type == ChatType.PRIVATE)
        async def test_cmd(message: Message, command: CommandObject) -> None:
            if not self.is_bot_admin(message):
                return
            pred = self.svc.model.predict(command.args or "")
            await message.answer(self.svc.explanation(pred, k=8, show_all=True))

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

    def is_bot_admin(self, message: Message) -> bool:
        return bool(message.from_user and message.from_user.id in self.settings.bot_admin_ids)

    async def run(self) -> None:
        try:
            await self.dp.start_polling(self.bot, allowed_updates=self.dp.resolve_used_update_types())
        finally:
            self.svc.save()


def build(settings: Settings) -> ModBot:
    path = Path(settings.model_path)
    model = (
        NgramModel.load(path) if path.exists()
        else NgramModel(categories=settings.categories, lemmatize=True, char_n=4, min_count=3, global_smoothing=3)
    )
    for c in settings.categories:
        model.add_category(c)
    service = ModerationService(model, Storage(settings.database_path), str(path), settings.save_every)
    return ModBot(settings, service)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    asyncio.run(build(Settings.from_env()).run())
