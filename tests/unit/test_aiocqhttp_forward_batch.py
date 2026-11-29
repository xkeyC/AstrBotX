"""A chain with a forward (or file) segment: the ordinary segments around it
stay together as one message instead of one message each."""

from unittest.mock import AsyncMock

import pytest

import astrbot.core.message.components as Comp
from astrbot.core.message.message_event_result import MessageChain
from astrbot.core.pipeline.respond.stage import (
    RespondStage,  # noqa: F401 — 预加载避免循环导入
)
from astrbot.core.platform.sources.aiocqhttp.aiocqhttp_message_event import (
    AiocqhttpMessageEvent,
)


@pytest.mark.asyncio
async def test_quote_at_and_text_stay_one_message_before_a_forward(monkeypatch):
    import asyncio

    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    bot = AsyncMock()
    calls = []

    async def call_action(action, **payload):
        calls.append((action, payload))

    bot.call_action = call_action

    async def send_group_msg(**payload):
        calls.append(("send_group_msg", payload))

    bot.send_group_msg = send_group_msg
    folded = Comp.Nodes(
        [Comp.Node(content=[Comp.Plain("完整原文")], name="完整回复", uin="10000")]
    )
    chain = MessageChain(
        [Comp.Reply(id="42"), Comp.At(qq="20017"), Comp.Plain("摘要"), folded]
    )

    await AiocqhttpMessageEvent.send_message(
        bot=bot, message_chain=chain, event=None, is_group=True, session_id="30003"
    )

    assert [action for action, _ in calls] == [
        "send_group_msg",
        "send_group_forward_msg",
    ]
    first = calls[0][1]["message"]
    types = [seg["type"] for seg in first]
    assert types[:2] == ["reply", "at"] and set(types[2:]) == {"text"}
    assert "摘要" in "".join(seg["data"].get("text", "") for seg in first)
    forward = calls[1][1]
    assert forward["group_id"] == "30003"
    assert forward["messages"][0]["data"]["content"][0]["data"]["text"] == "完整原文"


@pytest.mark.asyncio
async def test_text_after_a_forward_is_its_own_message(monkeypatch):
    import asyncio

    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    bot = AsyncMock()
    order = []

    async def call_action(action, **payload):
        order.append(action)

    async def send_private_msg(**payload):
        order.append(("text", [s["type"] for s in payload["message"]]))

    bot.call_action = call_action
    bot.send_private_msg = send_private_msg
    chain = MessageChain(
        [
            Comp.Plain("前"),
            Comp.Nodes([Comp.Node(content=[Comp.Plain("x")], name="n", uin="1")]),
            Comp.Plain("后"),
            Comp.Plain("还有"),
        ]
    )

    await AiocqhttpMessageEvent.send_message(
        bot=bot, message_chain=chain, event=None, is_group=False, session_id="5"
    )

    assert order == [
        ("text", ["text"]),
        "send_private_forward_msg",
        ("text", ["text", "text"]),
    ]
