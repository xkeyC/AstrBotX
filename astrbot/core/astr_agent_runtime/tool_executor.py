import asyncio
import time
import typing as T
import uuid
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from contextlib import aclosing, suppress
from copy import copy

import mcp

from astrbot import logger
from astrbot.core.agent.handoff import HandoffTool
from astrbot.core.agent.mcp_client import MCPTool
from astrbot.core.agent.message import Message
from astrbot.core.agent.run_context import ContextWrapper
from astrbot.core.agent.tool import FunctionTool, ToolSet
from astrbot.core.agent.tool_executor import BaseFunctionToolExecutor
from astrbot.core.astr_agent_runtime.context import AstrAgentContext
from astrbot.core.astr_agent_runtime.tools.computer_tools import (
    CuaKeyboardTypeTool,
    CuaMouseClickTool,
    CuaScreenshotTool,
    ExecuteShellTool,
    FileDownloadTool,
    FileEditTool,
    FileReadTool,
    FileUploadTool,
    FileWriteTool,
    GrepTool,
)
from astrbot.core.astr_agent_runtime.tools.tool_tasks import (
    TOOL_TASK_TOOL_NAME,
    register_tool_task,
    timeout_reminder,
)
from astrbot.core.message.components import Image
from astrbot.core.message.interactive_ui import ViewResult, emit_view
from astrbot.core.permission_rules import tool_mcp_server
from astrbot.core.provider.func_tool_manager import _PermissionGuardedTool
from astrbot.core.provider.register import llm_tools
from astrbot.core.star.tool_execution import call_local_llm_tool
from astrbot.core.utils.active_event_registry import active_event_registry
from astrbot.core.utils.astrbot_path import get_astrbot_temp_path
from astrbot.core.utils.image_ref_utils import is_supported_image_ref
from astrbot.core.utils.plugin_scope import plugin_id_for_callback, plugin_scope
from astrbot.core.utils.string_utils import normalize_and_dedupe_strings

BACKGROUND_TASK_RESULT_WOKE_USER_PROMPT = (
    "<system_reminder>\n"
    "A background task you initiated has completed. "
    "Use the existing conversation to decide what to do next. "
    "Do not send a message if no meaningful action is required. "
    "If contacting the user, explain why and refer to the task naturally. "
    "You can use `send_message_to_user` to send images, files, and other generated artifacts. "
    "Only messages sent through `send_message_to_user` are delivered to the user. "
    "Use it for all user-facing messages, including any necessary summary. "
    'When finished, respond only with "Task complete".\n\n'
    "# BACKGROUND TASK CONTEXT\n"
    "{background_task_result}"
    "\n</system_reminder>"
)


class FunctionToolExecutor(BaseFunctionToolExecutor[AstrAgentContext]):
    @classmethod
    def _collect_image_urls_from_args(cls, image_urls_raw: T.Any) -> list[str]:
        if image_urls_raw is None:
            return []

        if isinstance(image_urls_raw, str):
            return [image_urls_raw]

        if isinstance(image_urls_raw, (Sequence, AbstractSet)) and not isinstance(
            image_urls_raw, (str, bytes, bytearray)
        ):
            return [item for item in image_urls_raw if isinstance(item, str)]

        logger.debug(
            "Unsupported image_urls type in handoff tool args: %s",
            type(image_urls_raw).__name__,
        )
        return []

    @classmethod
    async def _collect_image_urls_from_message(
        cls, run_context: ContextWrapper[AstrAgentContext]
    ) -> list[str]:
        urls: list[str] = []
        event = getattr(run_context.context, "event", None)
        message_obj = getattr(event, "message_obj", None)
        message = getattr(message_obj, "message", None)
        if message:
            for idx, component in enumerate(message):
                if not isinstance(component, Image):
                    continue
                try:
                    path = await component.convert_to_file_path()
                    if path:
                        urls.append(path)
                except Exception as e:
                    logger.error(
                        "Failed to convert handoff image component at index %d: %s",
                        idx,
                        e,
                        exc_info=True,
                    )
        return urls

    @classmethod
    async def _collect_handoff_image_urls(
        cls,
        run_context: ContextWrapper[AstrAgentContext],
        image_urls_raw: T.Any,
    ) -> list[str]:
        candidates: list[str] = []
        candidates.extend(cls._collect_image_urls_from_args(image_urls_raw))
        candidates.extend(await cls._collect_image_urls_from_message(run_context))

        normalized = normalize_and_dedupe_strings(candidates)
        extensionless_local_roots = (get_astrbot_temp_path(),)
        sanitized = [
            item
            for item in normalized
            if is_supported_image_ref(
                item,
                allow_extensionless_existing_local_file=True,
                extensionless_local_roots=extensionless_local_roots,
            )
        ]
        dropped_count = len(normalized) - len(sanitized)
        if dropped_count > 0:
            logger.debug(
                "Dropped %d invalid image_urls entries in handoff image inputs.",
                dropped_count,
            )
        return sanitized

    @classmethod
    async def execute(cls, tool, run_context, **tool_args):
        """执行函数调用。

        Args:
            event (AstrMessageEvent): 事件对象, 当 origin 为 local 时必须提供。
            **kwargs: 函数调用的参数。

        Returns:
            AsyncGenerator[None | mcp.types.CallToolResult, None]

        """
        if isinstance(tool, HandoffTool):
            is_bg = tool_args.pop("background_task", False)
            # Caller-owned outputs must settle before the turn's stream closes.
            if is_bg and getattr(run_context.context, "send_to_user", True):
                async with aclosing(
                    cls._execute_handoff_background(tool, run_context, **tool_args)
                ) as results:
                    async for r in results:
                        yield r
                return
            async with aclosing(
                cls._execute_handoff(tool, run_context, **tool_args)
            ) as results:
                async for r in results:
                    yield r
            return

        elif isinstance(tool, MCPTool):
            async with aclosing(
                cls._execute_mcp(tool, run_context, **tool_args)
            ) as results:
                async for r in results:
                    yield r
            return

        elif tool.is_background_task and getattr(
            run_context.context, "send_to_user", True
        ):
            event = run_context.context.event
            if active_event_registry.get_background_stop_signal(event).is_set():
                return
            if isinstance(tool, _PermissionGuardedTool):
                perm_error = await tool.check_permission(run_context)
                if perm_error is not None:
                    yield mcp.types.CallToolResult(
                        content=[mcp.types.TextContent(type="text", text=perm_error)]
                    )
                    return
                if active_event_registry.get_background_stop_signal(event).is_set():
                    return
            task_id = uuid.uuid4().hex
            # The SDK may reuse the run context before the background task starts.
            run_context = copy(run_context)

            async def _run_in_background() -> None:
                try:
                    await cls._execute_background(
                        tool=tool,
                        run_context=run_context,
                        task_id=task_id,
                        **tool_args,
                    )
                except Exception as e:  # noqa: BLE001
                    logger.error(
                        f"Background task {task_id} failed: {e!s}",
                        exc_info=True,
                    )

            task = asyncio.create_task(_run_in_background())
            active_event_registry.register_background_task(event, task)
            text_content = mcp.types.TextContent(
                type="text",
                text=f"Background task submitted. task_id={task_id}",
            )
            yield mcp.types.CallToolResult(content=[text_content])

            return
        else:
            async with aclosing(
                cls._execute_local(tool, run_context, **tool_args)
            ) as results:
                async for r in results:
                    yield r
            return

    @classmethod
    def _get_runtime_computer_tools(
        cls,
        runtime: str,
        booter: str | None = None,
    ) -> dict[str, FunctionTool]:
        booter = "" if booter is None else str(booter).lower()
        if runtime == "sandbox":
            shell_tool = ExecuteShellTool()
            upload_tool = FileUploadTool()
            download_tool = FileDownloadTool()
            read_tool = FileReadTool()
            write_tool = FileWriteTool()
            edit_tool = FileEditTool()
            grep_tool = GrepTool()
            tools = {
                shell_tool.name: shell_tool,
                upload_tool.name: upload_tool,
                download_tool.name: download_tool,
                read_tool.name: read_tool,
                write_tool.name: write_tool,
                edit_tool.name: edit_tool,
                grep_tool.name: grep_tool,
            }
            if booter == "cua":
                screenshot_tool = CuaScreenshotTool()
                mouse_click_tool = CuaMouseClickTool()
                keyboard_type_tool = CuaKeyboardTypeTool()
                tools.update(
                    {
                        screenshot_tool.name: screenshot_tool,
                        mouse_click_tool.name: mouse_click_tool,
                        keyboard_type_tool.name: keyboard_type_tool,
                    }
                )
            return tools
        return {}

    @classmethod
    def _build_handoff_toolset(
        cls,
        run_context: ContextWrapper[AstrAgentContext],
        tools: list[str | FunctionTool] | None,
    ) -> ToolSet | None:
        toolset = ToolSet()
        if tools is not None:
            available_tools = run_context.tools
            for tool in tools:
                if isinstance(tool, str):
                    resolved = (
                        available_tools.get_tool(tool) if available_tools else None
                    )
                    if resolved is not None and resolved.active:
                        toolset.add_tool(resolved)
                elif isinstance(tool, FunctionTool):
                    toolset.add_tool(tool)
            return None if toolset.empty() else toolset

        ctx = run_context.context.context
        event = run_context.context.event
        cfg = ctx.get_config(umo=event.unified_msg_origin)
        provider_settings = cfg.get("provider_settings", {})
        runtime = str(provider_settings.get("computer_use_runtime", "none"))
        tool_mgr = (
            ctx.get_llm_tool_manager()
            if hasattr(ctx, "get_llm_tool_manager")
            else llm_tools
        )
        runtime_computer_tools = cls._get_runtime_computer_tools(
            runtime,
            provider_settings.get("sandbox", {}).get("booter"),
        )

        # Keep persona semantics aligned with the main agent: tools=None means
        # "all tools", including runtime computer-use tools.
        handoff_names = {
            tool.name for tool in tool_mgr.func_list if isinstance(tool, HandoffTool)
        }
        for registered_tool in tool_mgr.get_full_tool_set():
            if registered_tool.name not in handoff_names and registered_tool.active:
                toolset.add_tool(registered_tool)
        for runtime_tool in runtime_computer_tools.values():
            toolset.add_tool(runtime_tool)
        return None if toolset.empty() else toolset

    @classmethod
    async def _execute_handoff(
        cls,
        tool: HandoffTool,
        run_context: ContextWrapper[AstrAgentContext],
        *,
        image_urls_prepared: bool = False,
        **tool_args: T.Any,
    ):
        toolset = cls._build_handoff_toolset(run_context, tool.agent.tools)
        tool_args = dict(tool_args)
        input_ = tool_args.get("input")
        if image_urls_prepared:
            prepared_image_urls = tool_args.get("image_urls")
            if isinstance(prepared_image_urls, list):
                image_urls = prepared_image_urls
            else:
                logger.debug(
                    "Expected prepared handoff image_urls as list[str], got %s.",
                    type(prepared_image_urls).__name__,
                )
                image_urls = []
        else:
            image_urls = await cls._collect_handoff_image_urls(
                run_context,
                tool_args.get("image_urls"),
            )
        tool_args["image_urls"] = image_urls

        ctx = run_context.context.context
        event = run_context.context.event
        umo = event.unified_msg_origin

        prov_id = await ctx.get_current_chat_provider_id(umo)

        # prepare begin dialogs
        contexts = None
        dialogs = tool.agent.begin_dialogs
        if dialogs:
            contexts = []
            for dialog in dialogs:
                try:
                    contexts.append(
                        dialog
                        if isinstance(dialog, Message)
                        else Message.model_validate(dialog)
                    )
                except Exception:
                    continue

        config = ctx.get_config(umo=umo)
        prov_settings: dict = config.get("provider_settings", {})
        agent_max_step = int(
            config.get("agent_runner", {})
            .get("config", {})
            .get("misc", {})
            .get("max_steps", 128)
        )
        stream = prov_settings.get("streaming_response", False)
        llm_resp = await ctx.tool_loop_agent(
            event=event,
            chat_provider_id=prov_id,
            prompt=input_,
            image_urls=image_urls,
            system_prompt=tool.agent.instructions,
            tools=toolset,
            contexts=contexts,
            max_steps=agent_max_step,
            tool_call_timeout=run_context.tool_call_timeout,
            stream=stream,
            agent_context=AstrAgentContext(
                context=ctx,
                event=event,
                permissions=getattr(run_context.context, "permissions", None),
                send_to_user=getattr(run_context.context, "send_to_user", True),
                _output_turn=getattr(run_context.context, "_output_turn", None),
            ),
        )
        yield mcp.types.CallToolResult(
            content=[mcp.types.TextContent(type="text", text=llm_resp.completion_text)]
        )

    @classmethod
    async def _execute_handoff_background(
        cls,
        tool: HandoffTool,
        run_context: ContextWrapper[AstrAgentContext],
        **tool_args,
    ):
        """Execute a handoff as a background task.

        Immediately yields a success response with a task_id, then runs
        the subagent asynchronously.  When the subagent finishes, a
        ``AgentWakeupEvent`` is created so the main LLM can inform the
        user of the result – the same pattern used by
        ``_execute_background`` for regular background tasks.
        """
        event = run_context.context.event
        if active_event_registry.get_background_stop_signal(event).is_set():
            return
        task_id = uuid.uuid4().hex
        # The SDK may reuse the run context before the background handoff starts.
        run_context = copy(run_context)

        async def _run_handoff_in_background() -> None:
            try:
                await cls._do_handoff_background(
                    tool=tool,
                    run_context=run_context,
                    task_id=task_id,
                    **tool_args,
                )
            except Exception as e:  # noqa: BLE001
                logger.error(
                    f"Background handoff {task_id} ({tool.name}) failed: {e!s}",
                    exc_info=True,
                )

        task = asyncio.create_task(_run_handoff_in_background())
        active_event_registry.register_background_task(event, task)

        text_content = mcp.types.TextContent(
            type="text",
            text=(
                f"Background task dedicated to subagent '{tool.agent.name}' submitted. task_id={task_id}. "
                f"The subagent '{tool.agent.name}' is working on the task on hehalf you. "
                f"You will be notified when it finishes."
            ),
        )
        yield mcp.types.CallToolResult(content=[text_content])

    @classmethod
    async def _do_handoff_background(
        cls,
        tool: HandoffTool,
        run_context: ContextWrapper[AstrAgentContext],
        task_id: str,
        **tool_args,
    ) -> None:
        """Run the subagent handoff and, on completion, wake the main agent."""
        result = mcp.types.CallToolResult(content=[])
        tool_args = dict(tool_args)
        tool_args["image_urls"] = await cls._collect_handoff_image_urls(
            run_context,
            tool_args.get("image_urls"),
        )
        try:
            async for r in cls._execute_handoff(
                tool,
                run_context,
                image_urls_prepared=True,
                **tool_args,
            ):
                if isinstance(r, mcp.types.CallToolResult):
                    result.content.extend(r.content)
                    result.isError = result.isError or r.isError
                    if r.structuredContent is not None:
                        result.structuredContent = r.structuredContent
        except Exception as e:
            result.isError = True
            result.content.append(
                mcp.types.TextContent(
                    type="text",
                    text=f"error: Background task execution failed, internal error: {e!s}",
                )
            )

        await cls._deliver_background_result(
            run_context,
            result,
            task_id=task_id,
            tool_name=tool.name,
            tool_args=tool_args,
            subagent_name=tool.agent.name,
        )

    @staticmethod
    async def _deliver_background_result(
        run_context: ContextWrapper[AstrAgentContext],
        result: mcp.types.CallToolResult,
        **task_result,
    ) -> None:
        """Fork (K12): deliver a background result into the chat's own Codex
        thread, not through upstream's queued wake-up event."""
        event = run_context.context.event
        if active_event_registry.get_background_stop_signal(event).is_set():
            return
        from astrbot.core.agent.runners.codex.wake import run_codex_background_wake

        await run_codex_background_wake(
            run_context.context.context,
            event,
            {
                **task_result,
                "result": "".join(
                    content.text + "\n"
                    for content in result.content
                    if isinstance(content, mcp.types.TextContent)
                ),
            },
        )

    @classmethod
    async def _execute_background(
        cls,
        tool: FunctionTool,
        run_context: ContextWrapper[AstrAgentContext],
        task_id: str,
        **tool_args,
    ) -> None:
        # run the tool
        result = mcp.types.CallToolResult(content=[])
        try:
            async for r in cls._execute_local(
                tool,
                run_context,
                tool_call_timeout=getattr(tool, "execution_timeout", None) or 3600,
                allow_tool_task=False,
                **tool_args,
            ):
                if isinstance(r, mcp.types.CallToolResult):
                    result.content.extend(r.content)
                    result.isError = result.isError or r.isError
                    if r.structuredContent is not None:
                        result.structuredContent = r.structuredContent
        except Exception as e:
            result.isError = True
            result.content.append(
                mcp.types.TextContent(
                    type="text",
                    text=f"error: Background task execution failed, internal error: {e!s}",
                )
            )

        await cls._deliver_background_result(
            run_context,
            result,
            task_id=task_id,
            tool_name=tool.name,
            tool_args=tool_args,
        )

    @classmethod
    async def _execute_local(
        cls,
        tool: FunctionTool,
        run_context: ContextWrapper[AstrAgentContext],
        *,
        tool_call_timeout: int | None = None,
        allow_tool_task: bool = True,
        **tool_args,
    ):
        event = run_context.context.event
        if not event:
            raise ValueError("Event must be provided for local function tools.")
        # Kept running past the timeout only where the model can manage it
        # (the run offers astrbot_tool_task); elsewhere the timeout stops it.
        hand_over_on_timeout = (
            allow_tool_task
            and getattr(run_context, "tool_tasks", False) is True
            and tool.name != TOOL_TASK_TOOL_NAME
        )

        is_override_call = False
        for ty in type(tool).mro():
            if "call" in ty.__dict__ and ty.__dict__["call"] is not FunctionTool.call:
                is_override_call = True
                break

        # 检查 tool 下有没有 run 方法
        if not tool.handler and not hasattr(tool, "run") and not is_override_call:
            raise ValueError("Tool must have a valid handler or override 'run' method.")

        awaitable = None
        method_name = ""
        if tool.handler:
            awaitable = tool.handler
            method_name = "decorator_handler"
        elif is_override_call:
            awaitable = tool.call
            method_name = "call"
        elif hasattr(tool, "run"):
            awaitable = getattr(tool, "run")
            method_name = "run"
        if awaitable is None:
            raise ValueError("Tool must have a valid handler or override 'run' method.")

        effective_timeout = (
            tool_call_timeout or tool.execution_timeout or run_context.tool_call_timeout
        )
        wrapper = call_local_llm_tool(
            context=run_context,
            handler=awaitable,
            method_name=method_name,
            **tool_args,
        )
        plugin_id = plugin_id_for_callback(awaitable, tool.handler_module_path)
        # The tool runs in a task of its own, so that outliving the timeout
        # does not stop it: it becomes a tool task, and the model is reminded
        # and decides whether to wait for it or cancel it (tool_tasks). The
        # task still advances the tool one step per item asked for, and runs
        # every step and its cleanup itself, as the caller's task did before.
        outputs: list[mcp.types.CallToolResult | None] = []
        requests: asyncio.Queue[str] = asyncio.Queue()
        responses: asyncio.Queue[tuple[str, T.Any]] = asyncio.Queue()
        autonomous = False

        async def convert(resp: T.Any) -> mcp.types.CallToolResult | None:
            if resp is not None:
                if isinstance(resp, ViewResult):
                    if resp.name is None:
                        raise ValueError(
                            "Tools must create named views, not update a UI action."
                        )
                    await emit_view(
                        event,
                        tool.handler_module_path
                        or getattr(awaitable, "func", awaitable).__module__,
                        resp,
                    )
                    resp = resp.text
                if isinstance(resp, mcp.types.CallToolResult):
                    return resp
                text_content = mcp.types.TextContent(type="text", text=str(resp))
                return mcp.types.CallToolResult(content=[text_content])
            # NOTE: Tool 在这里直接请求发送消息给用户
            # TODO: 是否需要判断 event.get_result() 是否为空?
            # 如果为空,则说明没有发送消息给用户,并且返回值为空,将返回一个特殊的 TextContent,其内容如"工具没有返回内容"
            if res := run_context.context.event.get_result():
                if res.chain:
                    try:
                        chain = res.derive(res.chain)
                        chain.type = "tool_direct_result"
                        await event.send(chain)
                    except Exception as e:
                        logger.error(f"Tool 直接发送消息失败: {e}", exc_info=True)
            return None

        async def drive() -> None:
            async with aclosing(wrapper):
                while True:
                    if not autonomous and await requests.get() == "close":
                        return
                    try:
                        with plugin_scope(plugin_id):
                            resp = await anext(wrapper)
                    except StopAsyncIteration:
                        responses.put_nowait(("stop", None))
                        return
                    except Exception as e:  # noqa: BLE001 - handed to the caller
                        if autonomous:
                            raise
                        responses.put_nowait(("error", e))
                        return
                    if autonomous:
                        outputs.append(await convert(resp))
                    else:
                        # Converted (and a direct result sent) by the caller,
                        # outside the timed wait, as before.
                        responses.put_nowait(("item", resp))

        started_at = time.time()
        runner = asyncio.create_task(drive())
        handed_over = False
        try:
            while True:
                requests.put_nowait("next")
                getter = asyncio.ensure_future(responses.get())
                try:
                    done, _ = await asyncio.wait(
                        {getter, runner},
                        timeout=effective_timeout,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                finally:
                    if not getter.done():
                        getter.cancel()
                # The step may have finished just as the timeout fired: its
                # result is then in the getter or still queued.
                if getter.done() and not getter.cancelled():
                    message: tuple[str, T.Any] | None = getter.result()
                elif not responses.empty():
                    message = responses.get_nowait()
                else:
                    message = None
                if message is not None:
                    kind, value = message
                    if kind == "item":
                        yield await convert(value)
                        continue
                    await runner
                    if kind == "error":
                        raise value
                    return
                if runner in done:
                    runner.result()
                    return
                if not hand_over_on_timeout:
                    runner.cancel()
                    cancelled = False
                    while not runner.done():
                        try:
                            await asyncio.wait({runner})
                        except asyncio.CancelledError:
                            cancelled = True
                    if cancelled:
                        # The turn was cancelled meanwhile: that wins.
                        raise asyncio.CancelledError
                    raise Exception(
                        f"tool {tool.name} execution timeout after "
                        f"{effective_timeout} seconds.",
                    )
                # Still running after the timeout: keep it, remind the model.
                get_sender_id = getattr(event, "get_sender_id", None)
                starter = str(get_sender_id() or "") if callable(get_sender_id) else ""
                handed_over = True
                autonomous = True
                # Wakes the tool's task if it is waiting for the next request.
                requests.put_nowait("next")
                umo = str(getattr(event, "unified_msg_origin", ""))
                plugin_context = run_context.context.context
                get_group_id = getattr(event, "get_group_id", None)
                group_id = str(get_group_id() or "") if callable(get_group_id) else ""
                role = str(getattr(event, "role", "") or "member")

                async def report(entry, result) -> None:
                    # Nobody waited for it: the result reaches the model as a
                    # message from whoever called the tool.
                    from astrbot.core.agent.runners.codex.wake import (
                        run_tool_task_completion,
                    )

                    await run_tool_task_completion(
                        plugin_context,
                        session_str=umo,
                        sender_id=starter,
                        role=role,
                        group_id=group_id,
                        task_id=entry.id,
                        tool_name=entry.tool_name,
                        elapsed=entry.elapsed(),
                        result=result,
                    )

                entry = register_tool_task(
                    tool_name=tool.name,
                    umo=umo,
                    started_at=started_at,
                    task=runner,
                    outputs=outputs,
                    delivered=0,
                    sender_id=starter,
                    mcp_server=tool_mcp_server(tool),
                    on_unclaimed=report if umo else None,
                )
                if hasattr(event, "unified_msg_origin"):
                    # /stop cancels it like any background task.
                    active_event_registry.register_background_task(event, runner)
                logger.info(
                    "Tool %s still running after %ss; kept as tool task %s.",
                    tool.name,
                    effective_timeout,
                    entry.id,
                )
                yield mcp.types.CallToolResult(
                    content=[
                        mcp.types.TextContent(
                            type="text",
                            text=timeout_reminder(entry, effective_timeout),
                        )
                    ]
                )
                return
        except asyncio.CancelledError:
            # The turn was cancelled before the tool was handed over: the
            # tool stops with it, as before.
            if not handed_over and not runner.done():
                runner.cancel()
                # Repeated cancellation still waits for the tool's cleanup.
                while not runner.done():
                    with suppress(asyncio.CancelledError):
                        await asyncio.wait({runner})
            raise
        finally:
            if not handed_over and not runner.done():
                # Closed between items: the tool's own task closes it.
                requests.put_nowait("close")
                await runner

    @classmethod
    async def _execute_mcp(
        cls,
        tool: FunctionTool,
        run_context: ContextWrapper[AstrAgentContext],
        **tool_args,
    ):
        res = await tool.call(run_context, **tool_args)
        if not res:
            return
        yield res
