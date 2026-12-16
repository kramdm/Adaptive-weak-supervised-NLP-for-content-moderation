"""Offline OCR integration demo. No token, Telegram traffic or live database."""
import asyncio
import io
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from PIL import Image
from aiogram.methods import SendMessage, DeleteMessage, BanChatMember
from aiogram.types import MessageEntity

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modbot.bot import ModBot
from modbot.service import ModerationService
from modbot.classifier import NgramModel
from modbot.storage import Storage
from modbot.config import Settings
from scripts.e2e_check import FakeSession, ADMIN, GROUP, msg, upd


def sample(mid, caption=False):
    entities = [MessageEntity(type="custom_emoji", offset=i*2, length=2,
                              custom_emoji_id=str(i+1)) for i in range(4)]
    text = "🌟"*4
    fields = {"caption":text, "caption_entities":entities, "text":None} if caption else {"entities":entities}
    return msg(mid,text).model_copy(update=fields)


async def demo():
    settings = Settings(bot_token="123456:offline", database_path=":memory:")
    b = ModBot(settings, ModerationService(NgramModel(lemmatize=True), Storage()))
    b.bot.session = FakeSession()
    b.svc.storage.mark_started(ADMIN.id)
    # Fixed rule makes the moderation decision independent of the user's trained dictionary.
    b.svc.model.set_weight("спам", "spam", 1.)
    b.svc.update_setting(GROUP.id,"spam","auto","75%")
    files = {}
    with Image.open(ROOT/"scripts"/"ocr_sample.png") as strip:
        for i in range(4):
            buf = io.BytesIO()
            strip.crop((32*i,0,32*(i+1),32)).save(buf,format="WEBP",lossless=True)
            files[str(i+1)] = buf.getvalue()

    async def lookup(ids, **kwargs):
        return [SimpleNamespace(custom_emoji_id=k, file_id=k, file_size=len(files[k]),
                                is_video=False, is_animated=False) for k in reversed(ids)]

    async def download(key,destination,**kwargs):
        destination.write(files[key])

    b.bot.get_custom_emoji_stickers = AsyncMock(side_effect=lookup)
    b.bot.download = AsyncMock(side_effect=download)
    await b.dp.feed_update(b.bot, upd(message=sample(10)))
    await b.dp.feed_update(b.bot, upd(edited_message=sample(11,caption=True)))
    calls = b.bot.session.take()
    alerts = [c for c in calls if isinstance(c,SendMessage) and c.reply_markup]
    assert len(alerts)==2 and all("СПАМ" in c.text and "OCR" in c.text for c in alerts)
    assert not any(isinstance(c,(DeleteMessage,BanChatMember)) for c in calls)
    assert b.bot.download.await_count==4 and b.bot.get_custom_emoji_stickers.await_count==1
    st = b.svc.storage
    assert st.recognized(1)=="СПАМ" and st.message(1)["text"]=="🌟"*4
    assert st.alert(1)["bot_action"]=="alert"
    b.svc.feedback(1,GROUP.id,ADMIN.id,"alert_confirm","spam",resolution=(1,"del"))
    assert ("спам",) in b.svc.model.counts[str(GROUP.id)]
    assert not b.svc.model.counts.get("global")
    st.db.close()
    print("OCR: СПАМ | alerts: 2 | downloads: 4 + 0 | auto actions: 0 | local feedback: OK")


if __name__=="__main__":
    asyncio.run(demo())
