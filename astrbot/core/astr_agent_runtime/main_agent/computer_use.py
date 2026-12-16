"""Sandbox computer capabilities with their runtime instructions.

Fork: the local runtime is removed (sandbox or none only).
"""

from __future__ import annotations

import os

from astrbot.core import logger
from astrbot.core.agent.tool import ToolSet
from astrbot.core.astr_agent_runtime.context import (
    AstrAgentContext,
)
from astrbot.core.astr_agent_runtime.tools.computer_tools import (
    AnnotateExecutionTool,
    BrowserBatchExecTool,
    BrowserExecTool,
    CreateSkillCandidateTool,
    CreateSkillPayloadTool,
    CuaKeyboardTypeTool,
    CuaMouseClickTool,
    CuaScreenshotTool,
    EvaluateSkillCandidateTool,
    ExecuteShellTool,
    FileDownloadTool,
    FileEditTool,
    FileReadTool,
    FileUploadTool,
    FileWriteTool,
    GetExecutionHistoryTool,
    GetSkillPayloadTool,
    GrepTool,
    ListSkillCandidatesTool,
    ListSkillReleasesTool,
    PromoteSkillCandidateTool,
    RollbackSkillReleaseTool,
    RunBrowserSkillTool,
    SyncSkillReleaseTool,
)
from astrbot.core.provider.entities import ProviderRequest
from astrbot.core.star.context import Context

from .config import MainAgentBuildConfig

SANDBOX_MODE_PROMPT = (
    "You have access to a sandboxed environment and can execute shell commands and Python code securely."
    # "Your have extended skills library, such as PDF processing, image generation, data analysis, etc. "
    # "Before handling complex tasks, please retrieve and review the documentation in the in /app/skills/ directory. "
    # "If the current task matches the description of a specific skill, prioritize following the workflow defined by that skill."
    # "Use `ls /app/skills/` to list all available skills. "
    # "Use `cat /app/skills/{skill_name}/SKILL.md` to read the documentation of a specific skill."
    # "SKILL.md might be large, you can read the description first, which is located in the YAML frontmatter of the file."
    # "Use shell commands such as grep, sed, awk to extract relevant information from the documentation as needed.\n"
)


def _apply_sandbox_tools(
    config: MainAgentBuildConfig,
    req: ProviderRequest,
    session_id: str,
) -> str:
    """Register sandbox capabilities and return their runtime instructions.

    Args:
        config: Resolved sandbox settings.
        req: Request receiving the sandbox tool set.
        session_id: Session used to inspect already-booted sandbox capabilities.

    Returns:
        Runtime instructions, or an empty string for incomplete configuration.
    """
    if req.func_tool is None:
        req.func_tool = ToolSet()
    runtime_prompt = ""
    booter = config.sandbox_cfg.get("booter", "shipyard_neo")
    if booter == "shipyard":
        ep = config.sandbox_cfg.get("shipyard_endpoint", "")
        at = config.sandbox_cfg.get("shipyard_access_token", "")
        if not ep or not at:
            logger.error("Shipyard sandbox configuration is incomplete.")
            return ""
        os.environ["SHIPYARD_ENDPOINT"] = ep
        os.environ["SHIPYARD_ACCESS_TOKEN"] = at

    req.func_tool.add_tool(ExecuteShellTool())
    req.func_tool.add_tool(FileUploadTool())
    req.func_tool.add_tool(FileDownloadTool())
    req.func_tool.add_tool(FileReadTool())
    req.func_tool.add_tool(FileWriteTool())
    req.func_tool.add_tool(FileEditTool())
    req.func_tool.add_tool(GrepTool())
    if booter == "shipyard_neo":
        # Neo-specific path rule: filesystem tools operate relative to sandbox
        # workspace root. Do not prepend "/workspace".
        runtime_prompt += (
            "\n## Shipyard Neo File Path Rule\n"
            "When using sandbox filesystem tools (upload/download/read/write/list/delete), "
            "always pass paths relative to the sandbox workspace root. "
            "Example: use `baidu_homepage.png` instead of `/workspace/baidu_homepage.png`.\n"
        )

        runtime_prompt += (
            "\n## Neo Skill Lifecycle Workflow\n"
            "When user asks to create/update a reusable skill in Neo mode, use lifecycle tools instead of directly writing local skill folders.\n"
            "Preferred sequence:\n"
            "1) Use `astrbot_create_skill_payload` to store canonical payload content and get `payload_ref`.\n"
            "2) Use `astrbot_create_skill_candidate` with `skill_key` + `source_execution_ids` (and optional `payload_ref`) to create a candidate.\n"
            "3) Use `astrbot_promote_skill_candidate` to release: `stage=canary` for trial; `stage=stable` for production.\n"
            "For stable release, set `sync_to_local=true` to sync `payload.skill_markdown` into local `SKILL.md`.\n"
            "Do not treat ad-hoc generated files as reusable Neo skills unless they are captured via payload/candidate/release.\n"
            "To update an existing skill, create a new payload/candidate and promote a new release version; avoid patching old local folders directly.\n"
        )

        # Determine sandbox capabilities from an already-booted session.
        # If no session exists yet (first request), capabilities is None
        # and we register all tools conservatively.
        from astrbot.core.astr_agent_runtime.computer.computer_client import (
            session_booter,
        )

        sandbox_capabilities: list[str] | None = None
        existing_booter = session_booter.get(session_id)
        if existing_booter is not None:
            sandbox_capabilities = getattr(existing_booter, "capabilities", None)

        # Browser tools: only register if profile supports browser
        # (or if capabilities are unknown because sandbox hasn't booted yet)
        if sandbox_capabilities is None or "browser" in sandbox_capabilities:
            req.func_tool.add_tool(BrowserExecTool())
            req.func_tool.add_tool(BrowserBatchExecTool())
            req.func_tool.add_tool(RunBrowserSkillTool())

        # Neo-specific tools (always available for shipyard_neo)
        req.func_tool.add_tool(GetExecutionHistoryTool())
        req.func_tool.add_tool(AnnotateExecutionTool())
        req.func_tool.add_tool(CreateSkillPayloadTool())
        req.func_tool.add_tool(GetSkillPayloadTool())
        req.func_tool.add_tool(CreateSkillCandidateTool())
        req.func_tool.add_tool(ListSkillCandidatesTool())
        req.func_tool.add_tool(EvaluateSkillCandidateTool())
        req.func_tool.add_tool(PromoteSkillCandidateTool())
        req.func_tool.add_tool(ListSkillReleasesTool())
        req.func_tool.add_tool(RollbackSkillReleaseTool())
        req.func_tool.add_tool(SyncSkillReleaseTool())

    if booter == "cua":
        runtime_prompt += (
            "\n## CUA Desktop Control\n"
            "Use `astrbot_execute_shell` with `background=true` to launch GUI apps. "
            'Use Firefox for browser tasks, for example `firefox "https://example.com"`. '
            "After each visible step, call `astrbot_cua_screenshot` with "
            "`send_to_user=true` and `return_image_to_llm=true` so the user can "
            "monitor progress. When typing, inspect the screenshot first and confirm "
            "the target field is focused and empty or safe to append to. Use "
            "`astrbot_cua_mouse_click` for coordinates and `astrbot_cua_keyboard_type` "
            "for text input; use text=`\\n` for Enter.\n"
        )
        req.func_tool.add_tool(CuaScreenshotTool())
        req.func_tool.add_tool(CuaMouseClickTool())
        req.func_tool.add_tool(CuaKeyboardTypeTool())

    return f"{runtime_prompt}\n## Sandbox\n{SANDBOX_MODE_PROMPT}\n"


async def apply_computer_use(
    req: ProviderRequest,
    plugin_context: Context,
    config: MainAgentBuildConfig,
    agent_context: AstrAgentContext,
) -> None:
    """Register computer tools and append instructions for the selected runtime.

    Args:
        req: Request receiving computer tools and runtime instructions.
        plugin_context: Workspace services.
        config: Sandbox runtime settings.
        agent_context: Event and services used to resolve execution permissions.
    """
    runtime_prompt = ""
    if config.computer_use_runtime == "sandbox":
        runtime_prompt = _apply_sandbox_tools(config, req, req.session_id)
    if runtime_prompt:
        req.system_prompt += (
            f'\n<execution_environment runtime="{config.computer_use_runtime}">\n'
            f"{runtime_prompt.strip()}\n"
            "</execution_environment>\n"
        )
