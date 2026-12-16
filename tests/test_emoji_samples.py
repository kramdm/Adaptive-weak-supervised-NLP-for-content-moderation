import asyncio
import csv
import io
import sqlite3
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

from PIL import Image
from modbot.emoji_samples import Samples,make_samples
from scripts.export_ocr_samples import export


import tempfile
import os
from pathlib import Path
from unittest.mock import patch


def test_samples():
    with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,{"OCR_COLLECT":"0"}):
        run(Path(tmp))


def run(tmp_path):
    assert make_samples(None,"none") is None
    db=sqlite3.connect(tmp_path/"test.db")
    db.execute("create table alerts(id integer primary key, category text, status text)")
    db.executemany("insert into alerts values(?,?,?)",[(1,"spam","open"),(2,"spam","ok"),(3,"rude","ban")])
    root=tmp_path/"tiles"
    samples=Samples(db,root)
    msg=NS(entities=[NS(type="custom_emoji",custom_emoji_id=k) for k in ["21","21","22"]])
    for aid in [1,2,3]:
        samples.remember(aid,msg)
    st=[NS(custom_emoji_id=k,file_size=20,file_id=k,is_video=False,is_animated=False,set_name="secret/pack")
        for k in ["21","22"]]
    bot=NS(get_custom_emoji_stickers=AsyncMock(return_value=st))
    async def download(key,destination,timeout):
        src=io.BytesIO()
        Image.new("RGB",(24,24),"red").save(src,format="PNG")
        destination.write(src.getvalue())
    bot.download=download
    asyncio.run(samples.drain(bot))
    bot.get_custom_emoji_stickers.assert_not_awaited()
    db.execute("update alerts set status='del' where id=1")
    asyncio.run(Samples(db,root).drain(bot))
    bot.get_custom_emoji_stickers.assert_awaited_once_with(["21","22"],request_timeout=5)
    assert len(list(root.glob("*/*.png")))==1
    assert export(root)==1
    labels=root/"labels.csv"
    with labels.open(encoding="utf-8-sig") as f:
        row=next(csv.DictReader(f))
    assert row["label"]==row["split"]=="" and "secret" not in row["path"]
    content=labels.read_bytes()
    assert export(root)==0 and labels.read_bytes()==content
    asyncio.run(samples.collect(bot,["21","22"]))
    assert bot.get_custom_emoji_stickers.await_count==1
    db.close()



def test_confirmed_spam_handler(tmp_path, monkeypatch):
    from aiogram.types import CallbackQuery, MessageEntity
    from modbot.config import Settings
    from modbot.bot import build
    from scripts.e2e_check import ADMIN, FakeSession, msg, upd

    async def run_bot():
        monkeypatch.setenv("OCR_COLLECT", "1")
        bot = build(Settings(bot_token="123456:offline", database_path=str(tmp_path/"test.db"),
                             model_path=str(tmp_path/"model.json"), emoji_ocr=False))
        bot.bot.session = FakeSession()
        bot.svc.storage.mark_started(ADMIN.id)
        sticker = NS(custom_emoji_id="7",set_name="pack",file_id="file",file_size=90,
                     is_video=False,is_animated=False)
        bot.bot.get_custom_emoji_stickers = AsyncMock(return_value=[sticker])
        async def download(key, destination, timeout):
            im = io.BytesIO()
            Image.new("RGB",(20,20),"red").save(im,"PNG")
            destination.write(im.getvalue())
        bot.bot.download = download
        for mid,verb in [(1,"ok"),(2,"del")]:
            entities=[MessageEntity(type="custom_emoji",offset=2*i,length=2,custom_emoji_id="7")
                      for i in range(6)]
            m=msg(mid,"🌟"*6+" @contact").model_copy(update={"entities":entities})
            await bot.dp.feed_update(bot.bot,upd(message=m))
            bot.bot.get_custom_emoji_stickers.assert_not_awaited()
            cb=CallbackQuery(id=str(mid),from_user=ADMIN,chat_instance="test",data=f"m:{mid}:{verb}")
            await bot.dp.feed_update(bot.bot,upd(callback_query=cb))
            await bot.samples.task
            assert len(list(tmp_path.glob("ocr_samples/*/*.png")))==mid-1
        bot.svc.storage.db.close()

    asyncio.run(run_bot())
