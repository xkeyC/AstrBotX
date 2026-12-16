"""Sandbox disk notices: Bay's warning / recycle notice reach the agent as a message."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from astrbot.core.astr_agent_runtime.computer import disk_notice
from astrbot.core.astr_agent_runtime.computer.disk_notice import (
    CHECK_INTERVAL_SECONDS,
    WARNING_REPEAT_SECONDS,
    _NoticeState,
    build_disk_notice_prompt,
    pending_notice,
    select_notice,
)

WARNING = {
    "state": "warning",
    "warning": "Sandbox disk usage is 15.0 GiB of 20.0 GiB (75%) ...",
    "measured_at": "2026-11-29T10:00:00",
    "last_reclaimed_at": None,
    "reclaim_notice": None,
}
OK = {"state": "ok", "warning": None, "last_reclaimed_at": None, "reclaim_notice": None}


@pytest.fixture(autouse=True)
def _fresh_state(tmp_path, monkeypatch):
    monkeypatch.setattr(disk_notice, "_seen_file", lambda: tmp_path / "seen.json")
    disk_notice._states.clear()
    disk_notice._checks.clear()
    disk_notice._seen_reclaims = None
    disk_notice._notices_since = None
    yield
    disk_notice._states.clear()
    disk_notice._checks.clear()
    disk_notice._seen_reclaims = None


def test_warning_once_then_repeats_after_the_interval():
    state = _NoticeState()
    assert select_notice(state, WARNING, 0.0) == WARNING["warning"]
    assert select_notice(state, WARNING, 60.0) is None
    assert select_notice(state, WARNING, WARNING_REPEAT_SECONDS) == WARNING["warning"]


def test_dropping_below_the_ratio_rearms_the_warning():
    state = _NoticeState()
    select_notice(state, WARNING, 0.0)
    assert select_notice(state, OK, 10.0) is None
    assert select_notice(state, WARNING, 20.0) == WARNING["warning"]


def test_recycle_notice_once_per_recycle():
    state = _NoticeState()
    first = {**WARNING, "last_reclaimed_at": "t1", "reclaim_notice": "recycled at t1"}
    # (unparsable timestamps count as recent)
    assert select_notice(state, first, 0.0) == "recycled at t1"
    # The recycle notice covers the warning that follows right after it.
    assert select_notice(state, first, 1.0) is None
    second = {**OK, "last_reclaimed_at": "t2", "reclaim_notice": "recycled at t2"}
    assert select_notice(state, second, 3.0) == "recycled at t2"


def test_recycles_before_notices_started_count_as_told():
    since = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
    before = {**OK, "last_reclaimed_at": "2026-11-29T11:00:00", "reclaim_notice": "old"}
    after = {**OK, "last_reclaimed_at": "2026-11-29T13:00:00", "reclaim_notice": "new"}
    assert select_notice(_NoticeState(), before, 0.0, not_before=since) is None
    assert select_notice(_NoticeState(), after, 0.0, not_before=since) == "new"


def test_sdk_datetime_and_http_string_are_one_recycle():
    state = _NoticeState()
    when = datetime(2026, 11, 29, 10, 0, 0, 123000)
    first = {**OK, "last_reclaimed_at": when, "reclaim_notice": "n"}
    assert select_notice(state, first, 0.0) == "n"
    same = {
        **OK,
        "last_reclaimed_at": "2026-11-29T10:00:00.123000",
        "reclaim_notice": "n",
    }
    assert select_notice(state, same, 1.0) is None


@pytest.mark.asyncio
async def test_pending_notice_asks_bay_at_most_once_a_minute():
    booter = SimpleNamespace(
        sandbox_id="sb1", get_disk_usage=AsyncMock(return_value=WARNING)
    )
    assert await pending_notice(booter, now=100.0) == WARNING["warning"]
    assert await pending_notice(booter, now=100.0 + CHECK_INTERVAL_SECONDS / 2) is None
    assert booter.get_disk_usage.await_count == 1
    await pending_notice(booter, now=100.0 + CHECK_INTERVAL_SECONDS)
    assert booter.get_disk_usage.await_count == 2


@pytest.mark.asyncio
async def test_pending_notice_without_usage_is_quiet():
    booter = SimpleNamespace(
        sandbox_id="sb1", get_disk_usage=AsyncMock(return_value=None)
    )
    assert await pending_notice(booter, now=0.0) is None
    assert await pending_notice(SimpleNamespace(sandbox_id=""), now=0.0) is None


def test_prompt_marks_it_as_a_system_notice():
    prompt = build_disk_notice_prompt("Sandbox disk usage is high.")
    assert prompt.startswith("<sandbox_disk_notice>")
    assert "not a message from the user" in prompt
    assert "Sandbox disk usage is high." in prompt
    assert "empty message" in prompt


def _run_context(umo: str = "qq:GroupMessage:1"):
    event = SimpleNamespace(
        unified_msg_origin=umo,
        role="member",
        get_sender_id=lambda: "42",
        get_group_id=lambda: "1",
    )
    return SimpleNamespace(context=SimpleNamespace(event=event, context=object()))


@pytest.mark.asyncio
async def test_check_after_tool_delivers_a_separate_message():
    booter = SimpleNamespace(
        sandbox_id="sb1", get_disk_usage=AsyncMock(return_value=WARNING)
    )
    deliver = AsyncMock(return_value=True)
    with (
        patch.dict(
            "astrbot.core.astr_agent_runtime.computer.computer_client.session_booter",
            {"qq:GroupMessage:1": booter},
            clear=True,
        ),
        patch("astrbot.core.agent.runners.codex.wake.deliver_chat_event", deliver),
    ):
        disk_notice.check_after_tool(_run_context())
        await asyncio.gather(*disk_notice._checks.values())

    deliver.assert_awaited_once()
    kwargs = deliver.await_args.kwargs
    assert kwargs["session_str"] == "qq:GroupMessage:1"
    assert kwargs["sender_id"] == "42"
    assert kwargs["group_id"] == "1"
    assert WARNING["warning"] in kwargs["prompt"]


@pytest.mark.asyncio
async def test_check_after_tool_never_boots_a_sandbox():
    deliver = AsyncMock()
    with (
        patch.dict(
            "astrbot.core.astr_agent_runtime.computer.computer_client.session_booter",
            {},
            clear=True,
        ),
        patch("astrbot.core.agent.runners.codex.wake.deliver_chat_event", deliver),
    ):
        disk_notice.check_after_tool(_run_context())
    assert disk_notice._checks == {}
    deliver.assert_not_awaited()


@pytest.mark.asyncio
async def test_booter_reads_disk_usage_through_old_sdk_http_client():
    from astrbot.core.astr_agent_runtime.computer.booters.shipyard_neo import (
        ShipyardNeoBooter,
    )

    booter = ShipyardNeoBooter(endpoint_url="http://bay", access_token="t")
    http = SimpleNamespace(get=AsyncMock(return_value=WARNING))
    booter._sandbox = SimpleNamespace(
        id="sb1", _http=http
    )  # SDK without get_disk_usage
    assert await booter.get_disk_usage() == WARNING
    http.get.assert_awaited_once_with("/v1/sandboxes/sb1/disk")

    http.get = AsyncMock(side_effect=RuntimeError("404"))  # Bay without the endpoint
    assert await booter.get_disk_usage() is None


RECLAIMED = {
    **OK,
    # After the notice clock starts in each test.
    "last_reclaimed_at": (datetime.now(UTC) + timedelta(days=1)).isoformat(),
    "reclaim_notice": "recycled just now",
}


def _patched(booter, deliver):
    return (
        patch.dict(
            "astrbot.core.astr_agent_runtime.computer.computer_client.session_booter",
            {"qq:GroupMessage:1": booter},
            clear=True,
        ),
        patch("astrbot.core.agent.runners.codex.wake.deliver_chat_event", deliver),
    )


@pytest.mark.asyncio
async def test_announced_recycle_is_not_repeated_after_a_restart():
    booter = SimpleNamespace(
        sandbox_id="sb1", get_disk_usage=AsyncMock(return_value=RECLAIMED)
    )
    deliver = AsyncMock(return_value=True)
    a, b = _patched(booter, deliver)
    with a, b:
        disk_notice.check_after_tool(_run_context())
        await asyncio.gather(*disk_notice._checks.values())
        assert deliver.await_count == 1

        # AstrBot restarts: in-memory state gone, the file remains.
        disk_notice._states.clear()
        disk_notice._seen_reclaims = None
        disk_notice.check_after_tool(_run_context())
        await asyncio.gather(*disk_notice._checks.values())
    assert deliver.await_count == 1


@pytest.mark.asyncio
async def test_undelivered_notice_is_offered_again():
    booter = SimpleNamespace(
        sandbox_id="sb1", get_disk_usage=AsyncMock(return_value=RECLAIMED)
    )
    deliver = AsyncMock(side_effect=RuntimeError("platform down"))
    a, b = _patched(booter, deliver)
    with a, b:
        disk_notice.check_after_tool(_run_context())
        await asyncio.gather(*disk_notice._checks.values())
    state = disk_notice._states["sb1"]
    assert state.reclaim_seen is None
    assert select_notice(state, RECLAIMED, 1000.0) == "recycled just now"


def test_workspace_paths_become_relative_for_bay():
    from astrbot.core.astr_agent_runtime.computer.booters.shipyard_neo import (
        _normalize_neo_path,
    )

    assert _normalize_neo_path("/workspace/shots/page.png") == "shots/page.png"
    assert _normalize_neo_path("/workspace") == "."
    assert _normalize_neo_path("/workspace/") == "."
    assert _normalize_neo_path("shots/page.png") == "shots/page.png"
    assert _normalize_neo_path("/etc/passwd") == "/etc/passwd"  # Bay rejects it


@pytest.mark.asyncio
async def test_download_of_absolute_workspace_path(tmp_path):
    from astrbot.core.astr_agent_runtime.computer.booters.shipyard_neo import (
        ShipyardNeoBooter,
    )

    booter = ShipyardNeoBooter(endpoint_url="http://bay", access_token="t")
    fs = SimpleNamespace(download=AsyncMock(return_value=b"png"))
    booter._sandbox = SimpleNamespace(id="sb1", filesystem=fs)
    await booter.download_file("/workspace/shots/page.png", str(tmp_path / "p.png"))
    fs.download.assert_awaited_once_with("shots/page.png")


@pytest.mark.asyncio
async def test_deleting_the_workspace_root_is_refused():
    from astrbot.core.astr_agent_runtime.computer.booters.shipyard_neo import (
        NeoFileSystemComponent,
    )

    fs = SimpleNamespace(delete=AsyncMock())
    component = NeoFileSystemComponent(SimpleNamespace(filesystem=fs), shell=None)
    for path in (
        "/workspace",
        "/workspace/",
        ".",
        "./",
        "",
        "./.",
        "/workspace/tmp/..",
        "tmp/../",
    ):
        with pytest.raises(ValueError):
            await component.delete_file(path)
    await component.delete_file("/workspace/old.txt")
    fs.delete.assert_awaited_once_with("old.txt")


@pytest.mark.asyncio
async def test_recycle_long_after_start_is_still_told():
    """No age cap: hours between the recycle and the next use are normal."""
    disk_notice._load_seen()  # first start: the clock starts now
    later = datetime.now(UTC) + timedelta(seconds=1)
    recycled = {**OK, "last_reclaimed_at": later.isoformat(), "reclaim_notice": "late"}
    booter = SimpleNamespace(
        sandbox_id="sb1", get_disk_usage=AsyncMock(return_value=recycled)
    )
    # ... and announced however much later the sandbox is used again.
    assert await disk_notice.pending_notice(booter, now=1e9) == "late"


@pytest.mark.asyncio
async def test_recycle_from_before_the_first_start_is_not_told():
    old = {
        **OK,
        "last_reclaimed_at": "2026-01-01T00:00:00",
        "reclaim_notice": "old one",
    }
    booter = SimpleNamespace(
        sandbox_id="sb1", get_disk_usage=AsyncMock(return_value=old)
    )
    deliver = AsyncMock(return_value=True)
    a, b = _patched(booter, deliver)
    with a, b:
        disk_notice.check_after_tool(_run_context())
        await asyncio.gather(*disk_notice._checks.values())
        # Restart: the start time comes back from the file.
        disk_notice._states.clear()
        disk_notice._seen_reclaims = None
        disk_notice._notices_since = None
        disk_notice.check_after_tool(_run_context())
        await asyncio.gather(*disk_notice._checks.values())
    deliver.assert_not_awaited()


def test_an_older_recycle_mark_is_not_news():
    state = _NoticeState()
    t1 = {**OK, "last_reclaimed_at": "2026-11-29T10:00:00", "reclaim_notice": "t1"}
    t0 = {**OK, "last_reclaimed_at": "2026-11-28T10:00:00", "reclaim_notice": "t0"}
    assert select_notice(state, t1, 0.0) == "t1"
    assert select_notice(state, t0, 1.0) is None  # Bay withdrew t1, back to t0
    t2 = {**OK, "last_reclaimed_at": "2026-11-29T11:00:00", "reclaim_notice": "t2"}
    assert select_notice(state, t2, 2.0) == "t2"


@pytest.mark.asyncio
async def test_env_works_with_a_compound_background_command():
    import subprocess

    from astrbot.core.astr_agent_runtime.computer.booters.shipyard_neo import (
        NeoShellComponent,
    )

    shell = SimpleNamespace(
        exec=AsyncMock(return_value={"output": "", "success": True})
    )
    component = NeoShellComponent(SimpleNamespace(shell=shell))
    await component.exec(
        "(echo $GREETING) > /dev/null 2>&1",
        env={"GREETING": "hi there", "bad-name": "x"},
    )
    sent = shell.exec.await_args.args[0]
    assert sent.startswith("export GREETING='hi there' && ")
    assert "bad-name" not in sent
    subprocess.run(["sh", "-n", "-c", sent], check=True)  # noqa: ASYNC221 - syntax check
