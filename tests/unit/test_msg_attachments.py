import base64
import csv
import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from astrbot.builtin_stars.astrbot import group_chat_context as gcc
from astrbot.core import msg_attachments
from astrbot.core.astr_agent_runtime.tools import message_tools
from astrbot.core.astr_agent_runtime.tools.message_tools import (
    GetGroupMessageHistoryTool,
    GetMsgAttachmentTool,
)
from astrbot.core.db.sqlite import SQLiteDatabase
from astrbot.core.message.components import At, File, Image, Plain, Record, Reply, Video
from astrbot.core.message.message_event_result import MessageChain
from astrbot.core.platform.message_type import MessageType
from astrbot.core.platform_message_history_mgr import PlatformMessageHistoryManager


class FakeBot:
    """OneBot client answering get_msg and the file actions from tables."""

    def __init__(self, messages: dict[int, dict], actions: dict | None = None):
        self.messages = messages
        self.actions = actions or {}
        self.calls: list[tuple[str, dict]] = []
        self.routed_to: set = set()
        self.api = self

    async def call_action(self, action: str, **params):
        self.routed_to.add(params.pop("self_id", None))
        self.calls.append((action, params))
        if action == "get_msg":
            if params["message_id"] not in self.messages:
                raise RuntimeError("消息不存在")
            return self.messages[params["message_id"]]
        return self.actions[action](**params)


def group_event(bot=None, group_id="456", platform="aiocqhttp", message_id="111"):
    return SimpleNamespace(
        bot=bot,
        unified_msg_origin=f"qq:GroupMessage:{group_id}",
        message_obj=SimpleNamespace(
            group_id=group_id,
            message_id=message_id,
            sender=SimpleNamespace(user_id="u1", nickname="Alice"),
            timestamp=0,
        ),
        session=SimpleNamespace(session_id=group_id),
        get_platform_name=lambda: platform,
        get_platform_id=lambda: "qq",
        get_message_type=lambda: MessageType.GROUP_MESSAGE,
        get_sender_id=lambda: "u1",
        get_self_id=lambda: "999",
    )


def private_event(bot, user_id="u1"):
    event = group_event(bot)
    event.get_message_type = lambda: MessageType.FRIEND_MESSAGE
    event.get_sender_id = lambda: user_id
    event.message_obj.group_id = ""
    return event


def test_ids_count_media_parts_in_order():
    chain = [
        Plain("hi"),
        Image(file="a.jpg"),
        At(qq="1"),
        Record(file="v.amr"),
        File(name="/x/report.pdf", url="http://f"),
        Video(file="v.mp4"),
    ]
    ids = msg_attachments.media_ids("123", chain)
    assert [ids.get(id(c)) for c in chain] == [
        None,
        "123:0",
        None,
        "123:1",
        "123:2",
        "123:3",
    ]
    assert msg_attachments.label(chain[1], "123:0") == "[Image id=123:0]"
    assert msg_attachments.label(chain[3], "123:1") == "[Voice id=123:1]"
    assert msg_attachments.label(chain[4], "123:2") == "[File: report.pdf id=123:2]"
    assert msg_attachments.label(chain[1], None, "a cat") == "[Image: a cat]"
    # A non-numeric id (another platform's uuid) gets no attachment ids.
    assert msg_attachments.media_ids("abc-uuid", chain) == {}


def test_parse_id_and_workspace_target():
    assert msg_attachments.parse_id(" -5:2 ") == (-5, 2)
    with pytest.raises(msg_attachments.AttachmentError):
        msg_attachments.parse_id("5")
    assert (
        msg_attachments.workspace_target(None, "5:2", "a.jpg")
        == "attachments/5_2_a.jpg"
    )
    assert msg_attachments.workspace_target("in/cat.jpg", "5:2", "a.jpg") == (
        "in/cat.jpg"
    )
    assert msg_attachments.workspace_target("/workspace/x.png", "5:2", "a") == "x.png"
    for bad in ("../x", "a/../../x", "/etc/passwd"):
        with pytest.raises(msg_attachments.AttachmentError):
            msg_attachments.workspace_target(bad, "5:2", "a")


def _napcat_msg(segments, group_id=456, message_type="group", user_id=1):
    return {
        "message_type": message_type,
        "group_id": group_id,
        "user_id": user_id,
        "sender": {"user_id": user_id},
        "message": segments,
    }


@pytest.mark.asyncio
async def test_fetch_downloads_each_kind(tmp_path, monkeypatch):
    downloads = []

    async def fake_download(url, path):
        downloads.append(url)
        Path(path).write_bytes(b"x" * 3)
        return 3

    monkeypatch.setattr(msg_attachments, "_download", fake_download)
    segments = [
        {"type": "text", "data": {"text": "look"}},
        {"type": "image", "data": {"file": "ABC.jpg", "url": "https://img/a"}},
        {"type": "record", "data": {"file": "voicecode"}},
        {"type": "file", "data": {"file": "../r e.pdf", "file_id": "fid"}},
        {"type": "video", "data": {"file": "vidcode", "url": "https://vid"}},
    ]
    bot = FakeBot(
        {7: _napcat_msg(segments)},
        {
            "get_record": lambda file, out_format: {
                "base64": base64.b64encode(b"mp3data").decode()
            },
            "get_group_file_url": lambda file_id, group_id: {
                "data": {"url": f"https://file/{file_id}/{group_id}"}
            },
        },
    )
    event = group_event(bot)

    image = await msg_attachments.fetch(event, "7:0", str(tmp_path))
    assert (image.kind, image.name, image.size) == ("image", "ABC.jpg", 3)
    voice = await msg_attachments.fetch(event, "7:1", str(tmp_path))
    assert voice.kind == "voice" and voice.name == "voice_7_1.mp3"
    assert Path(voice.path).read_bytes() == b"mp3data"
    assert ("get_record", {"file": "voicecode", "out_format": "mp3"}) in bot.calls
    file = await msg_attachments.fetch(event, "7:2", str(tmp_path))
    assert file.kind == "file" and file.name == "r e.pdf"
    video = await msg_attachments.fetch(event, "7:3", str(tmp_path))
    assert video.kind == "video"
    assert downloads == ["https://img/a", "https://file/fid/456", "https://vid"]
    # Routed to this chat's bot account, as the adapter's own calls are.
    assert bot.routed_to == {999}

    with pytest.raises(msg_attachments.AttachmentError, match="no index 4"):
        await msg_attachments.fetch(event, "7:4", str(tmp_path))


@pytest.mark.asyncio
async def test_fetch_refuses_other_chats(tmp_path, monkeypatch):
    async def fake_download(url, path):  # pragma: no cover - must not run
        raise AssertionError("downloaded another chat's attachment")

    monkeypatch.setattr(msg_attachments, "_download", fake_download)
    image = [{"type": "image", "data": {"file": "a.jpg", "url": "https://a"}}]
    bot = FakeBot(
        {
            1: _napcat_msg(image, group_id=777),
            2: _napcat_msg(image, group_id=None, message_type="private", user_id=42),
        }
    )
    with pytest.raises(msg_attachments.AttachmentError, match="not from this chat"):
        await msg_attachments.fetch(group_event(bot), "1:0", str(tmp_path))
    # Another user's private message, asked from a private chat.
    with pytest.raises(msg_attachments.AttachmentError, match="not from this chat"):
        await msg_attachments.fetch(private_event(bot, "u1"), "2:0", str(tmp_path))
    # A group message asked from a private chat.
    with pytest.raises(msg_attachments.AttachmentError, match="not from this chat"):
        await msg_attachments.fetch(private_event(bot, "456"), "1:0", str(tmp_path))
    with pytest.raises(msg_attachments.AttachmentError, match="could not be fetched"):
        await msg_attachments.fetch(group_event(bot), "3:0", str(tmp_path))
    with pytest.raises(msg_attachments.AttachmentError, match="this platform"):
        await msg_attachments.fetch(
            group_event(bot, platform="telegram"), "1:0", str(tmp_path)
        )


@pytest.mark.asyncio
async def test_private_chat_fetches_its_own_messages(tmp_path, monkeypatch):
    async def fake_download(url, path):
        Path(path).write_bytes(b"img")
        return 3

    monkeypatch.setattr(msg_attachments, "_download", fake_download)
    image = [{"type": "image", "data": {"file": "a.jpg", "url": "https://a"}}]
    bot = FakeBot({2: _napcat_msg(image, message_type="private", user_id=42)})
    fetched = await msg_attachments.fetch(
        private_event(bot, "42"), "2:0", str(tmp_path)
    )
    assert fetched.size == 3


def _tool_context(event, runtime="none"):
    plugin_context = SimpleNamespace(
        get_config=lambda umo=None: {
            "provider_settings": {"computer_use_runtime": runtime}
        },
    )
    return SimpleNamespace(context=SimpleNamespace(event=event, context=plugin_context))


@pytest.mark.asyncio
async def test_tool_saves_into_host_workspace(tmp_path, monkeypatch):
    async def fake_download(url, path):
        Path(path).write_bytes(b"jpegbytes")
        return 9

    monkeypatch.setattr(msg_attachments, "_download", fake_download)
    monkeypatch.setattr(message_tools, "get_astrbot_temp_path", lambda: str(tmp_path))
    workspace = tmp_path / "ws"
    monkeypatch.setattr(message_tools, "workspace_root", lambda umo: workspace)
    image = [{"type": "image", "data": {"file": "cat.jpg", "url": "https://a"}}]
    event = group_event(FakeBot({5: _napcat_msg(image)}))
    tool = GetMsgAttachmentTool()

    result = await tool.call(_tool_context(event), id="5:0")
    assert "attachments/5_0_cat.jpg" in result
    assert (workspace / "attachments/5_0_cat.jpg").read_bytes() == b"jpegbytes"
    result = await tool.call(_tool_context(event), id="5:0", filename="pics/c.jpg")
    assert (workspace / "pics/c.jpg").read_bytes() == b"jpegbytes"
    # The download is not left behind on the host.
    assert not list((tmp_path / "msg_attachments").iterdir())

    assert (
        await tool.call(_tool_context(event), id="5:0", filename="../x")
    ).startswith("error:")
    assert (await tool.call(_tool_context(event), id="nope")).startswith("error:")


@pytest.mark.asyncio
async def test_tool_uploads_into_sandbox(tmp_path, monkeypatch):
    async def fake_download(url, path):
        Path(path).write_bytes(b"data")
        return 4

    uploads = []

    class Booter:
        async def upload_file(self, path, name):
            uploads.append((Path(path).read_bytes(), name))
            return {"success": True}

    async def fake_get_booter(ctx, umo):
        return Booter()

    monkeypatch.setattr(msg_attachments, "_download", fake_download)
    monkeypatch.setattr(message_tools, "get_astrbot_temp_path", lambda: str(tmp_path))
    monkeypatch.setattr(message_tools, "get_booter", fake_get_booter)
    files = [{"type": "file", "data": {"file": "a.zip", "url": "https://f"}}]
    event = group_event(FakeBot({6: _napcat_msg(files)}))

    result = await GetMsgAttachmentTool().call(
        _tool_context(event, runtime="sandbox"), id="6:0"
    )
    assert uploads == [(b"data", "attachments/6_0_a.zip")]
    assert "/workspace/attachments/6_0_a.zip" in result


@pytest.mark.asyncio
async def test_group_history_placeholders_carry_ids():
    context = gcc.GroupChatContext(MagicMock(), MagicMock())
    event = group_event(message_id="321")
    quoted = Reply(
        id="300",
        chain=[Plain("see"), Image(file="q.jpg")],
        sender_nickname="Bob",
        message_str="see",
    )
    event.get_messages = lambda: [
        Plain("hello"),
        Image(file="a.jpg"),
        Record(file="v.amr"),
        File(name="doc.pdf", url="http://f"),
        quoted,
    ]
    text = await context._format_message(event, {"image_caption": False})
    assert "[Image id=321:0]" in text
    assert "[Voice id=321:1]" in text
    assert "[File: doc.pdf id=321:2]" in text
    assert "[Quote(Bob: see[Image id=300:0])]" in text
    block = gcc._format_group_history_block([text], attachment_tool=True)
    assert "get_msg_attachment" in block
    assert "get_msg_attachment" not in gcc._format_group_history_block(
        ["[a]: hi"], attachment_tool=True
    )
    # Without the tool (no sandbox), ids but no invitation to use it.
    assert "get_msg_attachment" not in gcc._format_group_history_block([text])

    # Another platform: placeholders, no ids.
    other = group_event(platform="telegram", message_id="321")
    other.get_messages = lambda: [Image(file="a.jpg"), Video(file="v.mp4")]
    text = await context._format_message(other, {"image_caption": False})
    assert "[Image]" in text and "[Video]" in text and "id=" not in text


def _parse_csv(result: str) -> list[dict]:
    rows = [r for r in csv.reader(io.StringIO(result)) if len(r) > 1]
    return [dict(zip(rows[0], r, strict=True)) for r in rows[1:]]


@pytest.mark.asyncio
async def test_persisted_history_keeps_attachment_ids(tmp_path):
    db = SQLiteDatabase(str(tmp_path / "h.db"))
    manager = PlatformMessageHistoryManager(db)
    umo = "qq:GroupMessage:456"
    try:
        await manager.insert_message_chain(
            platform_id="qq",
            user_id=umo,
            message_chain=MessageChain(
                [Plain("pic"), Image(file="file:///p/a.png"), File(name="b.txt")]
            ),
            role="user",
            sender_id="u1",
            sender_name="Alice",
            message_id="888",
        )
        history = await manager.get("qq", umo)
        assert history[0].content["message"][1:] == [
            {"type": "image", "attachment_id": "888:0"},
            {"type": "file", "filename": "b.txt", "attachment_id": "888:1"},
        ]
        event = SimpleNamespace(
            unified_msg_origin=umo,
            get_message_type=lambda: MessageType.GROUP_MESSAGE,
            get_platform_id=lambda: "qq",
            get_extra=lambda key, default=None: default,
        )
        context = SimpleNamespace(
            context=SimpleNamespace(
                event=event,
                context=SimpleNamespace(
                    get_config=lambda umo: {
                        "provider_ltm_settings": {"group_message_history_enable": True}
                    },
                    message_history_manager=manager,
                ),
            )
        )
        rows = _parse_csv(await GetGroupMessageHistoryTool().call(context))
        assert rows[0]["text"] == "pic [Image id=888:0] [File: b.txt id=888:1]"
    finally:
        await db.engine.dispose()


@pytest.mark.asyncio
async def test_a_message_napcat_forgot_is_found_in_the_chat_history(
    tmp_path, monkeypatch
):
    """After a NapCat restart get_msg no longer knows the id; paging back
    through the group's history finds the message (and its fresh link)."""

    async def fake_download(url, path):
        Path(path).write_bytes(url.encode())
        return len(url)

    monkeypatch.setattr(msg_attachments, "_download", fake_download)

    found = _napcat_msg(
        [{"type": "image", "data": {"file": "a.jpg", "url": "https://new"}}]
    )

    def history(group_id, count, disable_get_url, message_seq=None):
        assert group_id == "456" and count == 100 and disable_get_url
        if message_seq == "20":
            # NapCat registers the ids it reads back.
            bot.messages[10] = found
        pages = {
            None: [{"message_id": 30, "time": 3}, {"message_id": 20, "time": 2}],
            "20": [
                {"message_id": 20, "time": 2},
                {"message_id": 10, "time": 1, "message": []},
            ],
        }
        return {"messages": pages[message_seq]}

    bot = FakeBot({}, {"get_group_msg_history": history})
    fetched = await msg_attachments.fetch(group_event(bot), "10:0", str(tmp_path))
    assert Path(fetched.path).read_bytes() == b"https://new"

    # Not in the history either: stops at its end with a clear error.
    def short_history(group_id, count, disable_get_url, message_seq=None):
        return {"messages": [{"message_id": 30, "time": 3}]}

    bot = FakeBot({}, {"get_group_msg_history": short_history})
    with pytest.raises(msg_attachments.AttachmentError, match="消息不存在"):
        await msg_attachments.fetch(group_event(bot), "10:0", str(tmp_path))


@pytest.mark.asyncio
async def test_a_cancelled_download_leaves_no_file(tmp_path, monkeypatch):
    import asyncio

    async def slow_download(url, path):
        Path(path).write_bytes(b"partial")
        await asyncio.sleep(10)

    monkeypatch.setattr(msg_attachments, "_download", slow_download)
    image = [{"type": "image", "data": {"file": "a.jpg", "url": "https://a"}}]
    bot = FakeBot({1: _napcat_msg(image)})
    task = asyncio.ensure_future(
        msg_attachments.fetch(group_event(bot), "1:0", str(tmp_path))
    )
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert list(tmp_path.iterdir()) == []


def test_tool_is_offered_in_sandboxed_napcat_groups_only():
    def context(runtime):
        return SimpleNamespace(
            get_config=lambda umo=None: {
                "provider_settings": {"computer_use_runtime": runtime}
            }
        )

    assert msg_attachments.tool_available(group_event(), context("sandbox"))
    assert not msg_attachments.tool_available(group_event(), context("none"))
    assert not msg_attachments.tool_available(
        group_event(platform="telegram"), context("sandbox")
    )
    assert not msg_attachments.tool_available(private_event(None), context("sandbox"))
