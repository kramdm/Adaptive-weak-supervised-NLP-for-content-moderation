"""Moderation logic independent of Telegram: scoring, alerts, learning, texts."""

from __future__ import annotations

import html
from dataclasses import dataclass

from .classifier import OK, NgramModel, Prediction
from .classifier.deobfuscate import decode
from .policy import SIGNAL_WEIGHTS, Action, CategorySettings, Decision, decide, label_for
from .storage import Storage

META_NAMES = {
    "<obf>": "текст замаскирован похожими символами",
    "<translit>": "русский текст латиницей (транслит)",
    "<url>": "ссылка", "<mention>": "@упоминание", "<phone>": "телефон", "<emoji>": "эмодзи",
    "<caps>": "капс", "<num>": "число", "<first_msg>": "первое сообщение в чате", "<new_member>": "новый участник",
}
CATEGORY_NAMES = {"spam": "Спам", "rude": "Грубость", OK: "Не нарушение", "violation": "Нарушение"}
ACTION_NAMES = {
    Action.NONE: "ничего",
    Action.ALERT: "алерт админам",
    Action.DELETE: "удалить",
    Action.DELETE_BAN: "удалить и забанить",
}


def cat_name(c: str | None) -> str:
    return CATEGORY_NAMES.get(c or "", c or "—")


def pct(x: float | None) -> str:
    return "выкл" if x is None else f"{round(100 * x)}%"


@dataclass
class Assessment:
    prediction: Prediction
    decision: Decision
    message_ref: int | None = None
    alert_id: int | None = None
    ocr_text: str | None = None
    emoji_review: bool = False
    emoji_reason: str | None = None
    action_error: str | None = None


class ModerationService:
    def __init__(
        self,
        model: NgramModel,
        storage: Storage,
        save_path: str | None = None,
        save_every: int = 20,
    ) -> None:
        self.model = model
        self.storage = storage
        self.save_path = save_path
        self.save_every = save_every
        self._unsaved = 0
        self._source = storage.training_source()
        if not hasattr(model, "feedback_cursor"):
            model.feedback_cursor = {}
        self._replay()

    def _replay(self) -> None:
        # Old databases have no events. Never guess which legacy labels are in the JSON.
        after = self.model.feedback_cursor.get(self._source, 0)
        for event_id, example in self.storage.pending_examples(after):
            example["context"] = tuple(example["context"])
            self.model.learn(**example)
            self.model.feedback_cursor[self._source] = event_id
            self._unsaved += 1

    @property
    def categories(self) -> list[str]:
        return self.model.categories

    # scoring -----------------------------------------------------------------
    def assess(
        self, chat_id: int, message_id: int, user_id: int | None, user_name: str | None, text: str,
        context: tuple[str, ...] = (),
        *, review_emoji: bool | str | None = False, opaque_emoji: bool = True,
        ocr_text: str | None = None,
    ) -> Assessment:
        pred = self.model.predict(text, chat_id, context)
        settings = self.storage.settings(chat_id, self.categories)
        decision = decide(pred, settings)
        reason = review_emoji if isinstance(review_emoji, str) else None
        review_emoji = bool(review_emoji) and "spam" in pred.scores
        # Ordinary decorations must not cancel an independent text action.
        if not opaque_emoji and decision.action in (Action.DELETE, Action.DELETE_BAN):
            review_emoji = False
        if review_emoji:
            # A custom-glyph message is opaque. Require human review even
            # if the fallback emoji alone would have triggered deletion.
            if decision.action == Action.NONE:
                decision = Decision(Action.ALERT, "spam", pred.scores["spam"].score)
            else:
                decision.action = Action.ALERT
        used_ocr = False
        if ocr_text and ocr_text != text:
            candidate = self.model.predict(ocr_text, chat_id, context)
            choice = decide(candidate, settings)
            if choice.action != Action.NONE and (
                decision.action == Action.NONE or
                (decision.action == Action.ALERT and choice.score > decision.score)
            ):
                # A recognized phrase may request review, never deletion or a ban.
                choice.action = Action.ALERT
                pred, decision = candidate, choice
                used_ocr = True
                review_emoji = True
                reason = "Классификатор нашёл признаки нарушения в тексте OCR."
        a = Assessment(pred, decision, emoji_review=review_emoji, emoji_reason=reason, ocr_text=ocr_text)
        if decision.action != Action.NONE:
            a.message_ref = self.storage.save_message(chat_id, message_id, user_id, user_name, text, context)
            self.storage.save_prediction(a.message_ref, pred.to_dict(), decision.action.value)
            a.alert_id = self.storage.create_alert(
                a.message_ref, decision.category, decision.score, decision.action.value,
                recognized=ocr_text if used_ocr else None,
            )
        return a

    # learning ----------------------------------------------------------------
    def feedback(self, message_ref: int, chat_id: int, admin_id: int | None, signal: str, category: str | None, *,
                 resolution: tuple[int, str] | None = None) -> str:
        """Record an admin signal and learn from it. Returns the label used."""
        weight = SIGNAL_WEIGHTS[signal]
        label = label_for(signal, category)
        msg = self.storage.message(message_ref)
        chat = self.storage.chat(chat_id)
        example = None
        if weight > 0 and msg and msg["text"]:
            recognized = self.storage.recognized(resolution[0]) if resolution else None
            example = dict(
                text=recognized or msg["text"], label=label, weight=weight, chat_id=chat_id,
                trust=chat["trust"] if chat else 1.0,
                share=not recognized and (bool(chat["share_to_global"]) if chat else True),
                context=tuple(filter(None, msg["context"].split(","))),
            )
        self.storage.add_feedback(message_ref, chat_id, admin_id, signal, label, weight,
                                  example=example, resolution=resolution)
        self._replay()
        if self.save_path and self._unsaved >= self.save_every:
            self.save()
        return label

    def save(self) -> None:
        if self.save_path:
            self.model.save(self.save_path)
            self._unsaved = 0

    def guess_category(self, text: str, chat_id: int) -> str:
        top = self.model.predict(text, chat_id).top
        return top.category if top and top.score > 0 else "violation"

    # settings ----------------------------------------------------------------
    def update_setting(self, chat_id: int, category: str, key: str, value: str) -> CategorySettings:
        """``/settings <category> <alert|auto|action> <value>``; raises ValueError on bad input."""
        if category not in self.categories:
            raise ValueError(f"неизвестная категория: {category}")
        s = self.storage.settings(chat_id, self.categories)[category]
        if key == "alert":
            s.alert_threshold = _parse_threshold(value)
        elif key == "auto":
            s.auto_threshold = None if value in ("off", "выкл") else _parse_threshold(value)
        elif key == "action":
            s.auto_action = {"delete": Action.DELETE, "ban": Action.DELETE_BAN, "delete_ban": Action.DELETE_BAN}[value]
        else:
            raise ValueError("ожидается alert, auto или action")
        if s.auto_threshold is not None and s.auto_threshold < s.alert_threshold:
            raise ValueError("авто-порог должен быть не ниже порога алерта")
        self.storage.save_settings(chat_id, category, s)
        return s

    # texts -------------------------------------------------------------------
    def explanation(self, pred: Prediction, k: int = 3, show_all: bool = False) -> str:
        lines = []
        for c, cs in sorted(pred.scores.items(), key=lambda kv: -kv[1].score):
            if cs.score <= 0:
                if show_all:
                    lines.append(f"{cat_name(c)} 0%: совпадений нет")
                continue
            reasons = ", ".join(
                (META_NAMES[m.ngram] if m.ngram in META_NAMES else f"«{html.escape(m.ngram)}»")
                + f" +{m.contribution:.2f}" + ("" if m.source == "global" else f" ({m.source})")
                for m in cs.top_reasons(k)
            )
            lines.append(f"{cat_name(c)} {pct(cs.score)}: {reasons}")
        if show_all and not any(cs.score > 0 for cs in pred.scores.values()):
            lines.append("Совпадений со словарями нет, скор 0%.")
        return "\n".join(lines) or "Совпадений со словарями нет, скор 0%."

    def alert_text(self, a: Assessment, chat_title: str, link: str | None, user_name: str | None, text: str, settings: CategorySettings) -> str:
        d = a.decision
        head = (
            f"<b>{'Авто-действие' if d.action not in (Action.NONE, Action.ALERT) else 'Подозрительное сообщение'}</b>"
            f" в «{html.escape(chat_title)}»"
        )
        body = html.escape(text if len(text) <= 600 else text[:600] + "…")
        lines = [
            head,
            f"Автор: {html.escape(user_name or 'неизвестно')}" + (f" · <a href=\"{link}\">сообщение</a>" if link else ""),
            f"<blockquote>{body}</blockquote>",
        ]
        if a.action_error:
            lines.append(html.escape(a.action_error[:250]))
        if a.ocr_text:
            lines.append("OCR (проверь вручную): <code>" + html.escape(a.ocr_text[:400]) + "</code>")
        if a.emoji_review:
            lines.append("Ручная проверка: " + html.escape(a.emoji_reason or "подозрительное сочетание эмодзи и контакта."))
        decoded, kind = decode(text)
        if kind:
            lines.append(f"Расшифровка: <i>{html.escape(decoded[:600])}</i>")
        lines += [
            f"<b>{cat_name(d.category)} {pct(d.score)}</b> (алерт от {pct(settings.alert_threshold)}, "
            f"авто от {pct(settings.auto_threshold)})",
            "Причины:\n" + self.explanation(a.prediction),
        ]
        if d.action not in (Action.NONE, Action.ALERT):
            lines.append(f"Бот уже выполнил: {ACTION_NAMES[d.action]}.")
        return "\n".join(lines)

    def settings_text(self, chat_id: int) -> str:
        rows = [
            f"{cat_name(c)} (<code>{c}</code>): алерт от {pct(s.alert_threshold)}, авто от {pct(s.auto_threshold)}, "
            f"действие: {ACTION_NAMES[s.auto_action]}"
            for c, s in self.storage.settings(chat_id, self.categories).items()
        ]
        return (
            "<b>Настройки модерации</b>\n" + "\n".join(rows) + "\n\nИзменить: <code>/settings spam alert 60</code>, "
            "<code>/settings spam auto 85</code>, <code>/settings spam auto off</code>, "
            "<code>/settings spam action ban</code> (или <code>delete</code>)"
        )


def _parse_threshold(value: str) -> float:
    value = value.strip()
    v = float(value.removesuffix("%").replace(",", "."))
    if value.endswith("%") or v > 1:
        v /= 100
    if not 0 < v <= 1:
        raise ValueError("порог должен быть от 1 до 100")
    return v
