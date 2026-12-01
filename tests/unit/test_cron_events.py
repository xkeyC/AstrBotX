"""Tests for synthetic cron event send accounting."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from astrbot.core.cron.events import CronMessageEvent
from astrbot.core.message.message_event_result import MessageChain
from astrbot.core.platform.message_session import MessageSession
from astrbot.core.star.context import Context


@pytest.fixture
def astrbot_caplog(caplog):
    """AstrBot's logger does not propagate to the root logger, so caplog only
    sees its records with the capture handler attached to it directly."""
    from astrbot.core import logger

    logger.addHandler(caplog.handler)
    yield caplog
    logger.removeHandler(caplog.handler)


@pytest.fixture
def cron_event(monkeypatch):
    """Create a real event with controlled transport and metric upload.

    Args:
        monkeypatch: Replaces network metric upload.

    Returns:
        Event, transport mock and metric mock.
    """
    send = AsyncMock(return_value=True)
    metric = AsyncMock()
    monkeypatch.setattr(
        "astrbot.core.platform.astr_message_event.Metric.upload", metric
    )
    event = CronMessageEvent(
        context=SimpleNamespace(send_message=send),
        session=MessageSession.from_str("test:FriendMessage:session-1"),
        message="scheduled task",
    )
    return event, send, metric


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcomes", [[False], [True], [False, True], [True, False], [False, False]]
)
@pytest.mark.parametrize("streaming", [False, True])
async def test_send_accounting_respects_context_result(cron_event, outcomes, streaming):
    event, send, metric = cron_event
    send.side_effect = outcomes

    async def chunks():
        for _ in outcomes:
            yield MessageChain().message("result")

    if streaming:
        await event.send_streaming(chunks())
    else:
        sent = False
        for outcome in outcomes:
            assert await event.send(MessageChain().message("result")) is None
            sent = sent or outcome
            assert event._has_send_oper is sent
    await asyncio.sleep(0)

    assert event._has_send_oper is any(outcomes)
    assert send.await_count == len(outcomes)
    assert metric.await_count == sum(outcomes)


@pytest.mark.asyncio
@pytest.mark.parametrize("prior_send", [False, True])
async def test_send_exception_preserves_accounting(cron_event, prior_send):
    event, send, metric = cron_event
    event._has_send_oper = prior_send
    error = OSError("controlled transport error")
    send.side_effect = error

    with pytest.raises(OSError) as caught:
        await event.send(MessageChain().message("result"))
    await asyncio.sleep(0)

    assert caught.value is error
    assert event._has_send_oper is prior_send
    metric.assert_not_awaited()


@pytest.mark.asyncio
async def test_none_message_does_not_send(cron_event):
    event, send, metric = cron_event
    await event.send(None)
    await asyncio.sleep(0)

    assert event._has_send_oper is False
    send.assert_not_awaited()
    metric.assert_not_awaited()


@pytest.mark.asyncio
async def test_missing_platform_does_not_record_send(cron_event, astrbot_caplog):
    event, _, metric = cron_event
    context = object.__new__(Context)
    context.platform_manager = SimpleNamespace(platform_insts=[])
    event.context_obj = context

    await event.send(MessageChain().message("result"))
    await asyncio.sleep(0)

    assert event._has_send_oper is False
    metric.assert_not_awaited()
    assert "cannot find platform" in astrbot_caplog.text


def _event_on(context) -> CronMessageEvent:
    return CronMessageEvent(
        context=context,
        session=MessageSession.from_str("qq:GroupMessage:123"),
        message="background task result",
    )


def test_bot_is_the_chat_platforms_client():
    """Plugin tools reach the platform through event.bot in wake-up turns too."""
    client = SimpleNamespace(api=SimpleNamespace())
    platforms = {"qq": SimpleNamespace(get_client=lambda: client)}
    event = _event_on(SimpleNamespace(get_platform_inst=platforms.get))

    assert event.bot is client
    assert getattr(event, "bot", None) is client


def test_bot_follows_a_restarted_platform():
    """Looked up on each use: a reconnected adapter's new client is used."""
    clients = iter([object(), object()])
    platform = SimpleNamespace(get_client=lambda: next(clients))
    event = _event_on(SimpleNamespace(get_platform_inst=lambda pid: platform))

    assert event.bot is not event.bot


@pytest.mark.parametrize(
    "context",
    [
        SimpleNamespace(get_platform_inst=lambda pid: None),
        SimpleNamespace(),
        SimpleNamespace(
            get_platform_inst=lambda pid: SimpleNamespace(
                get_client=lambda: (_ for _ in ()).throw(RuntimeError("down"))
            )
        ),
    ],
    ids=["platform-gone", "no-lookup", "client-fails"],
)
def test_bot_is_none_without_a_usable_client(context):
    assert getattr(_event_on(context), "bot", "missing") is None
