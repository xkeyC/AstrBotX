import time
import uuid
from typing import Any

from astrbot.core.message.components import Plain
from astrbot.core.message.message_event_result import MessageChain
from astrbot.core.platform.astr_message_event import (
    AstrMessageEvent,
    streaming_response_event,
)
from astrbot.core.platform.astrbot_message import AstrBotMessage, MessageMember
from astrbot.core.platform.message_session import MessageSession
from astrbot.core.platform.message_type import MessageType
from astrbot.core.platform.platform_metadata import PlatformMetadata


class CronMessageEvent(AstrMessageEvent):
    """Synthetic event used when a cron job triggers the main agent loop."""

    def __init__(
        self,
        *,
        context,
        session: MessageSession,
        message: str,
        sender_id: str = "astrbot",
        sender_name: str = "Scheduler",
        extras: dict[str, Any] | None = None,
        message_type: MessageType = MessageType.FRIEND_MESSAGE,
    ) -> None:
        platform_meta = PlatformMetadata(
            name="cron",
            description="CronJob",
            id=session.platform_id,
        )

        msg_obj = AstrBotMessage()
        msg_obj.type = message_type
        msg_obj.self_id = sender_id
        msg_obj.session_id = session.session_id
        msg_obj.message_id = uuid.uuid4().hex
        msg_obj.sender = MessageMember(user_id=session.session_id, nickname=sender_name)
        msg_obj.message = [Plain(message)]
        msg_obj.message_str = message
        msg_obj.raw_message = message
        msg_obj.timestamp = int(time.time())

        super().__init__(message, msg_obj, platform_meta, session.session_id)

        # Ensure we use the original session for sending messages
        self.session = session
        self.context_obj = context
        self.is_at_or_wake_command = True
        self.is_wake = True

        if extras:
            self._extras.update(extras)

    @property
    def bot(self) -> Any:
        """The chat platform's client, as a platform's own events carry it.

        Plugin tools reach the platform through ``event.bot`` (aiocqhttp's
        ``CQHttp``: group files, uploads, member lists...). Scheduled runs and
        wake-ups (a finished background task, subagent or command) are this
        synthetic event, so without it those tools fail in exactly the turns
        that report results. None when the platform is gone or has no client.
        """
        get_inst = getattr(self.context_obj, "get_platform_inst", None)
        if not callable(get_inst):
            return None
        try:
            platform = get_inst(self.session.platform_id)
            return platform.get_client() if platform is not None else None
        except Exception:  # noqa: BLE001 - a platform without a usable client
            return None

    async def send(self, message: MessageChain) -> None:
        if message is None:
            return
        # The outer event.send records delivery; suppress its nested public send.
        token = streaming_response_event.set(self)
        try:
            sent = await self.context_obj.send_message(self.session, message)
        finally:
            streaming_response_event.reset(token)
        if not sent:
            return
        await super().send(message)

    async def send_streaming(self, generator, use_fallback: bool = False) -> None:
        async for chain in generator:
            await self.send(chain)


__all__ = ["CronMessageEvent"]
