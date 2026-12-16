"""Explainable review rules for Telegram artwork and emoji-heavy promotions."""
from __future__ import annotations

import re
import unicodedata

import regex
from aiogram.types import Message

# Count complete glyphs, not the people inside a family or the digits in a keycap.
_CLUSTER = regex.compile(r"\X")
_PICTURE = regex.compile(r"\p{Extended_Pictographic}|\p{Regional_Indicator}|\u20e3")
_CONTACT = re.compile(
    r"(?<![\w./-])(?:https?://|tg://|www\.|(?:t\.me|telegram\.me)/)\S+"
    r"|(?<!\w)@[a-z0-9_]{4,32}\b|(?:\+7|\b8)(?:[\s()-]*\d){10}\b", re.I
)
_SALE = re.compile(
    r"\b(?:заработ\w*|доход\w*|выплат\w*|ваканси\w*|подработ\w*|инвест\w*|"
    r"казино|бонус\w*|выигр\w*|прибыл\w*|крипт\w*|usdt|btc|без вложений|"
    r"пиши(?:те)? (?:в )?(?:лс|личку|личные))\b", re.I
)
_INVISIBLE = str.maketrans("", "", "\u200b\u200c\u200d\u2060\ufeff\u00ad\ufe0f")


def review_reason(message: Message) -> str | None:
    text = message.text or message.caption or ""
    entities = message.entities if message.text else message.caption_entities
    entities = entities or []
    custom = [e for e in entities if e.type == "custom_emoji"]
    if not custom and not _PICTURE.search(text):
        return None
    clean = unicodedata.normalize("NFKC", text).translate(_INVISIBLE)
    hidden = any(e.type == "text_link" and _CONTACT.search(e.url or "") for e in entities)
    contact = hidden or bool(_CONTACT.search(clean)) or any(
        e.type in {"url", "mention", "text_mention", "phone_number"} for e in entities
    )
    destination = "скрытая ссылка" if hidden else "ссылка или контакт"
    if len(custom) >= 6 and contact:
        return f"Кастомных эмодзи: {len(custom)}, {destination}. Проверь изображение в чате."

    # Remove destinations before counting. A decorative URL is not an emoji banner.
    # Keep joiners and variation selectors in pictures, remove them in contacts.
    body = regex.sub(r"(?<=[\w./:@-])[\u200b\u200c\u200d\u2060\ufeff\u00ad\ufe0f]+(?=[\w./:@-])",
                     "", unicodedata.normalize("NFKC", text))
    body = _CONTACT.sub(" ", body)
    pictures = 0
    letters = 0
    for piece in _CLUSTER.finditer(body):
        glyph = piece.group()
        if _PICTURE.search(glyph):
            pictures += 1
        elif glyph[0].isalnum():
            letters += 1
    if len(custom) >= 12 and letters <= len(custom):
        ids = {getattr(e, "custom_emoji_id", None) for e in custom} - {None}
        if len(ids) >= 6:
            return f"Возможная надпись из кастомных эмодзи: {len(custom)} шт., разных: {len(ids)}."
    if not contact:
        return None
    if pictures >= 8 and letters <= 4:
        return f"Эмодзи: {pictures}, почти нет текста, {destination}."
    if pictures >= 4 and _SALE.search(_CONTACT.sub(" ", clean)):
        return f"Эмодзи: {pictures}, рекламная фраза и {destination}."
    return None
