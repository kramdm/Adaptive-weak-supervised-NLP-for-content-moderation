"""Bounded Telegram downloads and local CPU recognition of individual tiles."""
from __future__ import annotations

import asyncio
import hashlib
import io
import logging
import time
from pathlib import Path

log = logging.getLogger(__name__)
MAX_BYTES = 512 * 1024
MAX_IDS = 24


class LimitedBuffer(io.BytesIO):
    def write(self, chunk):
        if self.tell() + len(chunk) > MAX_BYTES:
            raise ValueError("Oversized emoji")
        return super().write(chunk)


def reconstruct(text, entities, chars):
    """Offsets in Telegram are UTF-16 units, even when the prefix contains emoji."""
    data = text.encode("utf-16-le")
    out = []
    cursor = known = 0
    for ent in sorted(entities, key=lambda e: e.offset):
        start = ent.offset * 2
        end = start + ent.length * 2
        if start < cursor or end <= start or end > len(data):
            return None
        out.append(data[cursor:start].decode("utf-16-le"))
        char = chars.get(ent.custom_emoji_id, "?")
        known += char != "?"
        out.append(char)
        cursor = end
    out.append(data[cursor:].decode("utf-16-le"))
    if known < 3 or known < len(entities) * .6:
        return None
    return "".join(out)


class EmojiOCR:
    def __init__(self, storage, model_path, threshold):
        self.db = storage.db
        self.path = Path(model_path)
        self.threshold = threshold
        self.lock = asyncio.Lock()
        self.reader = None
        self.version = None
        self.disabled = False
        self.retry_after = 0.0

    def _init(self):
        from .ocr_reader import Reader
        import torch
        torch.set_num_threads(min(4, torch.get_num_threads()))
        reader = Reader(self.path, device="cpu", threshold=self.threshold)
        version = hashlib.sha256(self.path.read_bytes()).hexdigest() + f":v1:{self.threshold}"
        return reader, version

    def _read(self, files):
        from PIL import Image
        images, ids = [], []
        for key, payload in files.items():
            try:
                with Image.open(io.BytesIO(payload), formats=["WEBP", "PNG", "JPEG"]) as im:
                    if max(im.size) > 1024 or getattr(im, "is_animated", False):
                        continue
                    images.append(im.convert("RGBA"))
                    ids.append(key)
            except (OSError, ValueError, Image.DecompressionBombError):
                continue
        return {key: row["char"] for key, row in zip(ids, self.reader.read(images))}

    async def _fetch(self, bot, ids):
        stickers = await bot.get_custom_emoji_stickers(ids, request_timeout=4)
        limit = asyncio.Semaphore(4)

        async def fetch(sticker):
            key = sticker.custom_emoji_id
            if key not in ids:
                return None
            animated = getattr(sticker, "is_animated", False) or getattr(sticker, "is_video", False)
            obj = getattr(sticker, "thumbnail", None) if animated else sticker
            if obj is None or (getattr(obj, "file_size", None) or 0) > MAX_BYTES:
                return key, None
            async with limit:
                buf = LimitedBuffer()
                try:
                    await bot.download(obj.file_id, destination=buf, timeout=4)
                    return key, buf.getvalue()
                except Exception as exc:
                    log.debug("Emoji download failed: %s", type(exc).__name__)
                    return None

        results = await asyncio.gather(*(fetch(st) for st in stickers))
        files = dict(item for item in results if item is not None)
        chars = {key: "?" for key, payload in files.items() if payload is None}
        payloads = {key: data for key, data in files.items() if data}
        if payloads:
            chars.update(await asyncio.to_thread(self._read, payloads))
        return chars

    async def _resolve(self, bot, ids):
        async with self.lock:
            if self.disabled:
                return {}
            if self.reader is None:
                try:
                    self.reader, self.version = await asyncio.to_thread(self._init)
                except Exception as exc:
                    self.disabled = True
                    log.warning("Emoji OCR disabled: %s. Check OCR_MODEL_PATH and dependencies.", type(exc).__name__)
                    return {}
            now = int(time.time())
            marks = ",".join("?" for _ in ids)
            chars = {r[0]: r[1] for r in self.db.execute(
                f"SELECT emoji_id, glyph FROM emoji_ocr_cache WHERE version=? AND expires>? AND emoji_id IN ({marks})",
                (self.version, now, *ids))}
            missing = [key for key in ids if key not in chars]
            if missing and time.monotonic() >= self.retry_after:
                try:
                    added = await asyncio.wait_for(self._fetch(bot, missing), timeout=7)
                except Exception as exc:
                    log.warning("Emoji OCR unavailable: %s", type(exc).__name__)
                    self.retry_after = time.monotonic() + 15
                    return chars
                if added:
                    with self.db:
                        self.db.executemany(
                            "INSERT OR REPLACE INTO emoji_ocr_cache(emoji_id,version,glyph,expires) VALUES (?,?,?,?)",
                            [(key, self.version, char, now + (86400 if char=="?" else 2592000))
                             for key,char in added.items()])
                        self.db.execute("DELETE FROM emoji_ocr_cache WHERE expires<=?", (now,))
                        if self.db.execute("SELECT count(*) FROM emoji_ocr_cache").fetchone()[0] > 10000:
                            self.db.execute("DELETE FROM emoji_ocr_cache WHERE rowid IN "
                                            "(SELECT rowid FROM emoji_ocr_cache ORDER BY expires LIMIT 500)")
                    chars.update(added)
            return chars

    async def decode(self, bot, message):
        if self.disabled:
            return None
        entities = [e for e in (message.entities or message.caption_entities or [])
                    if e.type=="custom_emoji" and e.custom_emoji_id]
        if not 3 <= len(entities) <= 128:
            return None
        ids = list(dict.fromkeys(e.custom_emoji_id for e in entities))
        if len(ids) > MAX_IDS:
            return None
        try:
            chars = await asyncio.wait_for(self._resolve(bot, ids), timeout=15 if self.reader is None else 9)
            return reconstruct(message.text or message.caption or "", entities, chars)
        except Exception as exc:
            log.warning("Emoji OCR skipped: %s", type(exc).__name__)
            return None
