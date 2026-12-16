"""Tells the agent, in a message of its own, that its sandbox disk is filling up.

Bay measures each sandbox against its profile's disk budget (workspace plus
what the container wrote outside it) and reports it on
``GET /v1/sandboxes/{id}/disk``: a warning from the warn ratio (70 %), and a
notice once the full budget made it recycle the container. Neither is put into
a tool result, where the agent may filter it out; after a sandbox tool call
the notice arrives as a separate message in the chat's running turn
(``deliver_chat_event``), at most once per event:

* a recycle notice once per recycle (``last_reclaimed_at``);
* the warning when usage first reaches the warn ratio, then again every
  ``WARNING_REPEAT_SECONDS`` while it stays there, re-armed once usage drops.

Bay is asked at most every ``CHECK_INTERVAL_SECONDS`` per sandbox.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from astrbot import logger

CHECK_INTERVAL_SECONDS = 60.0
WARNING_REPEAT_SECONDS = 30 * 60.0


@dataclass
class _NoticeState:
    checked_at: float = 0.0
    warned_at: float | None = None
    reclaim_seen: str | None = None


_states: dict[str, _NoticeState] = {}
_checks: dict[str, asyncio.Task] = {}
#: sandbox id -> last_reclaimed_at already announced, kept across restarts.
_seen_reclaims: dict[str, str] | None = None
#: When this AstrBot first ran with disk notices. Recycles before it may have
#: been told by an older build, or concern work long gone: they are not
#: announced. Kept in the same file.
_notices_since: datetime | None = None
_SEEN_FILE_NAME = "sandbox_disk_notices.json"
_SEEN_MAX_ENTRIES = 1000


def _seen_file() -> Path:
    from astrbot.core.utils.astrbot_path import get_astrbot_data_path

    return Path(get_astrbot_data_path()) / _SEEN_FILE_NAME


def _save_seen() -> None:
    try:
        path = _seen_file()
        tmp = path.with_suffix(".tmp")
        data = {
            "since": (_notices_since or datetime.now(UTC)).isoformat(),
            "seen": _seen_reclaims or {},
        }
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(path)
    except OSError as e:
        logger.debug("[Computer] Could not save sandbox disk notices: %s", e)


def _load_seen() -> dict[str, str]:
    global _seen_reclaims, _notices_since
    if _seen_reclaims is None:
        try:
            data = json.loads(_seen_file().read_text(encoding="utf-8"))
            _seen_reclaims = {str(k): str(v) for k, v in data["seen"].items()}
            _notices_since = _as_utc(data["since"])
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            _seen_reclaims = {}
            _notices_since = None
        if _notices_since is None:
            # First run: start the clock now and keep it.
            _notices_since = datetime.now(UTC)
            _save_seen()
    return _seen_reclaims


def _remember_reclaim(sandbox_id: str, reclaimed_at: str) -> None:
    seen = _load_seen()
    seen[sandbox_id] = reclaimed_at
    while len(seen) > _SEEN_MAX_ENTRIES:
        seen.pop(next(iter(seen)))
    _save_seen()


def _state_for(sandbox_id: str) -> _NoticeState:
    state = _states.get(sandbox_id)
    if state is None:
        state = _NoticeState(reclaim_seen=_load_seen().get(sandbox_id))
        _states[sandbox_id] = state
    return state


def _as_utc(value: Any) -> datetime | None:
    """Bay's timestamps: naive UTC datetimes or their ISO strings."""
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    if not isinstance(value, datetime):
        return None
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def _reclaim_key(value: Any) -> str:
    """One spelling per instant: the SDK gives datetimes, raw HTTP strings."""
    when = _as_utc(value)
    return when.isoformat() if when is not None else str(value)


def select_notice(
    state: _NoticeState,
    usage: dict[str, Any],
    now: float,
    not_before: datetime | None = None,
) -> str | None:
    """The notice to send for this measurement, updating ``state``; or None.

    Args:
        not_before: Recycles before this count as already announced.
    """
    reclaimed_at = usage.get("last_reclaimed_at")
    notice = usage.get("reclaim_notice")
    key = _reclaim_key(reclaimed_at) if reclaimed_at else None
    when = _as_utc(reclaimed_at)
    seen = _as_utc(state.reclaim_seen) if state.reclaim_seen else None
    # Only a later recycle is news: Bay may fall back to an older mark when a
    # recycle it had announced fails.
    newer = key != state.reclaim_seen and (seen is None or when is None or when > seen)
    if key and notice and newer:
        state.reclaim_seen = key
        if not_before is None or when is None or when >= not_before:
            state.warned_at = now  # the recycle notice already says what to clean
            return str(notice)
    if usage.get("state") == "warning" and usage.get("warning"):
        if state.warned_at is None or now - state.warned_at >= WARNING_REPEAT_SECONDS:
            state.warned_at = now
            return str(usage["warning"])
        return None
    if usage.get("state") == "ok":
        state.warned_at = None
    return None


def build_disk_notice_prompt(notice: str) -> str:
    """The message that carries a disk notice to the agent."""
    return "\n".join(
        [
            "<sandbox_disk_notice>",
            "A system notice about your sandbox, not a message from the user.",
            notice.strip(),
            "Clean up in the sandbox, then carry on with what you were doing: if "
            "you are in the middle of answering the user, finish that answer. "
            "Mention the disk only if the cleanup or a recycled container affects "
            "what they asked for. Only when this notice arrives on its own and "
            "nothing needs to be said, reply with an empty message.",
            "</sandbox_disk_notice>",
        ]
    )


async def pending_notice(booter: Any, *, now: float | None = None) -> str | None:
    """Ask Bay about ``booter``'s sandbox and return a notice that is due."""
    sandbox_id = str(getattr(booter, "sandbox_id", "") or "")
    get_usage = getattr(booter, "get_disk_usage", None)
    if not sandbox_id or not callable(get_usage):
        return None
    now = time.monotonic() if now is None else now
    state = _state_for(sandbox_id)
    if state.checked_at and now - state.checked_at < CHECK_INTERVAL_SECONDS:
        return None
    state.checked_at = now
    usage = await get_usage()
    if not usage:
        return None
    return select_notice(state, usage, now, not_before=_notices_since)


def check_after_tool(run_context: Any) -> None:
    """Schedule a disk check for the chat whose sandbox a tool just used.

    Only a sandbox that is already up is checked; this never boots one.
    """
    from astrbot.core.astr_agent_runtime.computer.computer_client import session_booter

    event = getattr(getattr(run_context, "context", None), "event", None)
    umo = str(getattr(event, "unified_msg_origin", "") or "")
    booter = session_booter.get(umo) if umo else None
    if booter is None or not callable(getattr(booter, "get_disk_usage", None)):
        return
    if umo in _checks:
        return
    plugin_context = getattr(getattr(run_context, "context", None), "context", None)
    task = asyncio.create_task(
        _check_and_deliver(plugin_context, event, umo, booter),
        name=f"sandbox-disk-check-{umo}",
    )
    _checks[umo] = task
    task.add_done_callback(lambda _t, key=umo: _checks.pop(key, None))


async def _check_and_deliver(
    plugin_context: Any, event: Any, umo: str, booter: Any
) -> None:
    from astrbot.core.agent.runners.codex.wake import deliver_chat_event

    sandbox_id = str(getattr(booter, "sandbox_id", "") or "")
    if plugin_context is None:
        return
    before = replace(_state_for(sandbox_id)) if sandbox_id else None
    try:
        notice = await pending_notice(booter)
        if not notice:
            state = _states.get(sandbox_id)
            # A recycle the age cap counted as already told is remembered too,
            # or the next start (with the file present) would announce it.
            if (
                before is not None
                and state
                and state.reclaim_seen != before.reclaim_seen
            ):
                _remember_reclaim(sandbox_id, state.reclaim_seen or "")
            return
        logger.info("[Computer] Sandbox disk notice for %s: %s", umo, notice)
        await deliver_chat_event(
            plugin_context,
            session_str=umo,
            sender_id=str(event.get_sender_id() or ""),
            role=getattr(event, "role", "") or "member",
            group_id=str(event.get_group_id() or ""),
            prompt=build_disk_notice_prompt(notice),
        )
        state = _states.get(sandbox_id)
        if before is not None and state and state.reclaim_seen != before.reclaim_seen:
            _remember_reclaim(sandbox_id, state.reclaim_seen or "")
    except Exception as e:  # noqa: BLE001 - a notice must never break a tool call
        logger.warning("[Computer] Sandbox disk notice for %s failed: %s", umo, e)
        state = _states.get(sandbox_id)
        if before is not None and state is not None:
            # Not delivered: offer it again on the next check.
            state.warned_at = before.warned_at
            state.reclaim_seen = before.reclaim_seen
