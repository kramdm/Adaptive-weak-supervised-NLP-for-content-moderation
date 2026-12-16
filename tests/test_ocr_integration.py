import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from modbot.emoji_ocr import EmojiOCR, reconstruct, LimitedBuffer, MAX_BYTES
from modbot.storage import Storage
from modbot.classifier import NgramModel
from modbot.service import ModerationService
from modbot.policy import Action


def test_real_ocr_pipeline():
    pytest.importorskip("torch")
    pytest.importorskip("PIL")
    from scripts.check_ocr import demo
    asyncio.run(demo())


def entities(ids):
    return [NS(type="custom_emoji", custom_emoji_id=k, offset=3+2*i, length=2)
            for i,k in enumerate(ids)]


def test_surrogates_repeated_ids_and_abstention():
    text = "😀 " + "⭐️"*4 + "!"
    e = entities("1213")
    assert reconstruct(text, e[::-1], {"1":"Т","2":"Е","3":"А"}) == "😀 ТЕТА!"
    assert reconstruct(text, e, {"1":"Т","2":"Е"}) == "😀 ТЕТ?!"
    assert reconstruct(text, e, {"1":"Т"}) is None
    assert reconstruct(text, e+e, {"1":"Т"}) is None


def test_cache_reuse_after_restart_and_model_version(tmp_path):
    async def run():
        file = tmp_path/"tmp.db"
        msg = NS(entities=entities("1213"),text="😀 "+"⭐️"*4)
        for version,expected in [("v1",1),("v1",0),("v2",1)]:
            st = Storage(file)
            reader = EmojiOCR(st,"unused",.9)
            reader.reader, reader.version = object(),version
            reader._fetch = AsyncMock(return_value={"1":"М","2":"А","3":"А"})
            assert await reader.decode(None,msg)=="😀 МАМА"
            assert reader._fetch.await_count==expected
            st.db.close()
    asyncio.run(run())


def test_thumbnail_missing_and_download_error():
    async def run():
        reader = EmojiOCR(Storage(),"unused",.9)
        reader.reader,reader.version=object(),"v"
        reader._read=lambda files: {k:"А" for k in files}
        bot=NS(get_custom_emoji_stickers=AsyncMock(return_value=[
            NS(custom_emoji_id="1", is_video=True,is_animated=False,thumbnail=NS(file_id="thumb",file_size=1)),
            NS(custom_emoji_id="2", is_video=True,is_animated=False,thumbnail=None),
            NS(custom_emoji_id="3", is_video=False,is_animated=False,file_id="bad",file_size=1)]))
        async def download(key,destination,**kw):
            if key=="bad":
                raise TimeoutError
            assert key=="thumb"
            destination.write(b"1")
        bot.download=download
        assert await reader._fetch(bot,["1","2","3"])=={"1":"А","2":"?"}
        bot.get_custom_emoji_stickers=AsyncMock(side_effect=TimeoutError)
        assert await reader.decode(bot, NS(entities=entities("1213"),text="😀 "+"⭐️"*4)) is None
    asyncio.run(run())


def test_buffer_limit():
    with pytest.raises(ValueError):
        LimitedBuffer().write(b"x"*(MAX_BYTES+1))


def test_missing_weights_keeps_rules(tmp_path):
    reader = EmojiOCR(Storage(),tmp_path/"missing.pt",.9)
    reader._init=lambda: (_ for _ in ()).throw(FileNotFoundError())
    assert asyncio.run(reader.decode(None,NS(entities=entities("123")))) is None
    assert reader.disabled
    s=ModerationService(NgramModel(),Storage())
    a=s.assess(1,1,1,"name","🌟"*12,review_emoji=True)
    assert a.decision.action==Action.ALERT


def test_ocr_cannot_suppress_original_and_escapes_html():
    svc=ModerationService(NgramModel(),Storage())
    svc.model.set_weight("выигрыш","spam",1)
    svc.update_setting(1,"spam","auto","80%")
    a=svc.assess(1,1,1,"test","выигрыш",ocr_text="<test>")
    assert a.decision.action==Action.DELETE_BAN
    text=svc.alert_text(a,"group",None,"test","выигрыш",svc.storage.settings(1,["spam"])["spam"])
    assert "&lt;test&gt;" in text
