"""Opt-in sampling of custom emoji from confirmed spam. No automatic labels."""
import asyncio
import hashlib
import io
import json
import logging
import os
import time
from pathlib import Path

from .emoji_ocr import LimitedBuffer, MAX_BYTES, MAX_IDS

log = logging.getLogger(__name__)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def png(payload):
    from PIL import Image
    with Image.open(io.BytesIO(payload), formats=["PNG", "JPEG", "WEBP"]) as im:
        if max(im.size) > 1024 or getattr(im, "is_animated", False):
            return None
        im.thumbnail((160, 160))
        frame = im.convert("RGBA")
        if not frame.getbbox():
            return None
        buf = io.BytesIO()
        Image.frombytes("RGBA", frame.size, frame.tobytes()).save(buf, format="PNG")
        return buf.getvalue()


class Samples:
    def __init__(self, db, folder, limit=3000):
        self.db, self.folder, self.limit = db, Path(folder), limit
        self.task = None
        db.executescript("""
            CREATE TABLE IF NOT EXISTS emoji_candidates(
                alert_id INTEGER PRIMARY KEY, ids TEXT NOT NULL, created INTEGER NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS emoji_samples(
                key TEXT PRIMARY KEY, image TEXT NOT NULL, pack TEXT NOT NULL);
        """)

    def remember(self, alert_id, message):
        entities = message.entities or message.caption_entities or []
        ids = list(dict.fromkeys(e.custom_emoji_id for e in entities
                                 if e.type=="custom_emoji" and e.custom_emoji_id))
        if not ids:
            return
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO emoji_candidates(alert_id,ids,created) VALUES(?,?,?)",
                            (alert_id,json.dumps(ids[:MAX_IDS]),int(time.time())))

    def wake(self, bot):
        if self.task is None or self.task.done():
            self.task = asyncio.create_task(self.drain(bot))

    async def drain(self, bot):
        try:
            with self.db:
                self.db.execute("""DELETE FROM emoji_candidates WHERE created<? OR alert_id IN
                    (SELECT id FROM alerts WHERE status NOT IN ('open','del','ban','confirm'))""",
                    (int(time.time())-7*86400,))
            while True:
                row = self.db.execute("""SELECT c.alert_id,c.ids FROM emoji_candidates c
                    JOIN alerts a ON a.id=c.alert_id
                    WHERE a.category='spam' AND a.status IN ('del','ban','confirm')
                    AND c.attempts<3 ORDER BY c.attempts,c.alert_id LIMIT 1""").fetchone()
                if row is None:
                    return
                aid, raw = row
                try:
                    await asyncio.wait_for(self.collect(bot,json.loads(raw)), 40)
                except Exception as exc:
                    log.warning("Sample download deferred (%s)", type(exc).__name__)
                    with self.db:
                        self.db.execute("UPDATE emoji_candidates SET attempts=attempts+1 WHERE alert_id=?", (aid,))
                    await asyncio.sleep(5)
                    continue
                with self.db:
                    self.db.execute("DELETE FROM emoji_candidates WHERE alert_id=?", (aid,))
        except Exception as exc:
            log.warning("Sample collection stopped (%s)",type(exc).__name__)

    async def collect(self, bot, ids):
        missing = [key for key in ids if not self.db.execute(
            "SELECT 1 FROM emoji_samples WHERE key=?", (digest(key.encode()),)).fetchone()]
        room = self.limit-self.db.execute("SELECT count(*) FROM emoji_samples").fetchone()[0]
        if room <= 0 or not missing:
            return
        requested = missing[:room]
        stickers = await bot.get_custom_emoji_stickers(requested, request_timeout=5)
        for st in stickers:
            key = st.custom_emoji_id
            if key not in requested:
                continue
            obj = st.thumbnail if st.is_video or st.is_animated else st
            if not obj or (obj.file_size or 0)>MAX_BYTES:
                continue
            buffer = LimitedBuffer()
            await bot.download(obj.file_id,destination=buffer,timeout=5)
            try:
                data = await asyncio.to_thread(png,buffer.getvalue())
            except (OSError,ValueError):
                continue
            if not data:
                continue
            image = digest(data)
            pack = digest(st.set_name.encode())[:20] if st.set_name else "unknown"
            old = self.db.execute("SELECT pack FROM emoji_samples WHERE image=?", (image,)).fetchone()
            if old:
                pack = old[0]
            target = self.folder / pack / (image+".png")
            if not target.exists():
                target.parent.mkdir(parents=True,exist_ok=True)
                temp = target.with_suffix(".part")
                temp.write_bytes(data)
                os.replace(temp,target)
            with self.db:
                self.db.execute("INSERT OR IGNORE INTO emoji_samples VALUES (?,?,?)",
                                (digest(key.encode()),image,pack))


def make_samples(storage, database_path):
    if str(database_path) == ":memory:":
        return None
    if os.getenv("OCR_COLLECT","0").strip().lower() not in {"1","true","yes","on"}:
        return None
    return Samples(storage.db,Path(database_path).parent/"ocr_samples")

