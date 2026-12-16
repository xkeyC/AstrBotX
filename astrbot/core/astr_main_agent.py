"""Request helpers of the Codex runner (fork).

The pieces of AstrBot's former main-agent module that the Codex request path
(``codex_request.prepare_codex_request``) still uses: persona, skills, quoted
messages, knowledge base, sandbox and cron tools, and the persona tool scope.
Upstream replaced that module with ``astr_agent_runtime.main_agent``, which
builds AstrBot's own agent; the fork runs Codex instead, so it keeps these.
"""

from __future__ import annotations

import copy
import datetime
import json
import os
import zoneinfo
from dataclasses import dataclass, field
from pathlib import Path

from astrbot.core import logger, msg_attachments
from astrbot.core.agent.context.persistent_context import MESSAGE_META_UNIT
from astrbot.core.agent.mcp_client import MCPTool
from astrbot.core.agent.message import TextPart
from astrbot.core.agent.tool import ToolSet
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
from astrbot.core.astr_agent_runtime.tools.cron_tools import FutureTaskTool
from astrbot.core.astr_agent_runtime.tools.knowledge_base_tools import (
    KnowledgeBaseQueryTool,
    retrieve_knowledge_base,
)
from astrbot.core.astr_main_agent_resources import (
    CHATUI_INLINE_GENUI_SYSTEM_PROMPT,
    CHATUI_SPECIAL_DEFAULT_PERSONA_PROMPT,
    LLM_SAFETY_MODE_SYSTEM_PROMPT,
    SANDBOX_MODE_PROMPT,
)
from astrbot.core.conversation_mgr import Conversation
from astrbot.core.db import BaseDatabase
from astrbot.core.event_llm_overrides import (
    get_event_policy_persona_id,
    get_event_selected_persona_id,
)
from astrbot.core.message.components import Reply
from astrbot.core.persona_error_reply import (
    extract_persona_custom_error_message_from_persona,
    set_persona_custom_error_message_on_event,
)
from astrbot.core.platform.astr_message_event import AstrMessageEvent
from astrbot.core.provider import Provider
from astrbot.core.provider.entities import ProviderRequest
from astrbot.core.provider.register import llm_tools
from astrbot.core.skills.skill_manager import (
    SkillInfo,
    SkillManager,
    build_skills_prompt,
)
from astrbot.core.star.context import Context
from astrbot.core.star.star import star_registry
from astrbot.core.star.star_handler import star_map
from astrbot.core.utils.astrbot_path import (
    get_astrbot_workspaces_path,
)
from astrbot.core.utils.quoted_message.settings import (
    SETTINGS as DEFAULT_QUOTED_MESSAGE_SETTINGS,
)
from astrbot.core.utils.quoted_message.settings import (
    QuotedMessageParserSettings,
)
from astrbot.core.utils.quoted_message_parser import (
    extract_quoted_message_text,
)
from astrbot.core.workspace import (
    normalize_umo_for_workspace,
    resolve_workspace_root_for_umo,
)

PERSONA_ALLOWED_TOOLS_EXTRA_KEY = "_persona_allowed_tools"


ANIMATION_CAPTION_NOTICE = (
    "\n<system_notice>\n"
    "Input images at positions {indices} (1-based) are animations (e.g. GIFs), "
    "each converted to a single image of frames in reading order. "
    "Describe them as animations, including motion or changes; "
    "do not mention the conversion or frame layout.\n"
    "</system_notice>"
)


WEEKDAY_NAMES = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)


@dataclass(slots=True)
class MainAgentBuildConfig:
    """The main agent build configuration.
    Most of the configs can be found in the cmd_config.json"""

    tool_call_timeout: int
    """The timeout (in seconds) for a tool call.
    When the tool call exceeds this time,
    a timeout error as a tool result will be returned.
    """
    tool_schema_mode: str = "full"
    """The tool schema mode: full, skills_like, or search_registry."""
    provider_wake_prefix: str = ""
    """The wake prefix for the provider. If the user message does not start with this prefix,
    the main agent will not be triggered."""
    streaming_response: bool = True
    """Whether to use streaming response."""
    sanitize_context_by_modalities: bool = False
    """Whether to sanitize the context based on the provider's supported modalities.
    This will remove unsupported message types(e.g. image) from the context to prevent issues."""
    kb_agentic_mode: bool = False
    """Whether to use agentic mode for knowledge base retrieval.
    This will inject the knowledge base query tool into the main agent's toolset to allow dynamic querying."""
    file_extract_enabled: bool = False
    """Whether to enable file content extraction for uploaded files."""
    file_extract_prov: str = "moonshotai"
    """The file extraction provider."""
    file_extract_msh_api_key: str = ""
    """The API key for Moonshot AI file extraction provider."""
    context_limit_reached_strategy: str = "truncate_by_turns"
    """The strategy to handle context length limit reached."""
    llm_compress_instruction: str = ""
    """The instruction for compression in llm_compress strategy."""
    llm_compress_keep_recent_ratio: float = 0.15
    """Percent of current context tokens to keep as exact recent context during llm_compress strategy."""
    llm_compress_provider_id: str = ""
    """The provider ID for the LLM used in context compression."""
    max_context_length: int = 50
    """The maximum number of turns to keep in context. -1 means no limit.
    This enforce max turns before compression"""
    dequeue_context_length: int = 10
    """The number of oldest turns to remove when context length limit is reached."""
    fallback_max_context_tokens: int = 128000
    """Fallback max context tokens. When max_context_tokens is 0 and the model is not in LLM_METADATAS, use this value."""
    llm_safety_mode: bool = True
    """This will inject healthy and safe system prompt into the main agent,
    to prevent LLM output harmful information"""
    safety_mode_strategy: str = "system_prompt"
    computer_use_runtime: str = "none"
    """The runtime for agent computer use: none or sandbox."""
    sandbox_cfg: dict = field(default_factory=dict)
    add_cron_tools: bool = True
    """This will add cron job management tools to the main agent for proactive cron job execution."""
    provider_settings: dict = field(default_factory=dict)
    fallback_provider_ids: list[str] = field(default_factory=list)
    request_max_retries: int = 5
    timezone: str | None = None
    max_quoted_fallback_images: int = 20
    """Maximum number of images injected from quoted-message fallback extraction."""


def _set_persona_allowed_tools(
    event: AstrMessageEvent,
    persona: dict | None,
) -> None:
    if persona and persona.get("tools") is not None:
        event.set_extra(
            PERSONA_ALLOWED_TOOLS_EXTRA_KEY,
            {
                str(tool_name).strip()
                for tool_name in persona.get("tools", [])
                if str(tool_name).strip()
            },
        )
    else:
        event.set_extra(PERSONA_ALLOWED_TOOLS_EXTRA_KEY, None)


def _filter_tools_by_persona_scope(
    event: AstrMessageEvent,
    req: ProviderRequest,
) -> None:
    if not req.func_tool:
        return

    allowed_tools = event.get_extra(PERSONA_ALLOWED_TOOLS_EXTRA_KEY)
    if allowed_tools is None:
        return
    if not isinstance(allowed_tools, set):
        allowed_tools = {
            str(tool_name).strip()
            for tool_name in allowed_tools
            if str(tool_name).strip()
        }

    for tool in list(req.func_tool.tools):
        if tool.name not in allowed_tools:
            req.func_tool.remove_tool(tool.name)


async def _get_session_conv(
    event: AstrMessageEvent, plugin_context: Context
) -> Conversation:
    conv_mgr = plugin_context.conversation_manager
    umo = event.unified_msg_origin
    cid = await conv_mgr.get_curr_conversation_id(umo)
    if not cid:
        cid = await conv_mgr.new_conversation(umo, event.get_platform_id())
    conversation = await conv_mgr.get_conversation(umo, cid)
    if not conversation:
        cid = await conv_mgr.new_conversation(umo, event.get_platform_id())
        conversation = await conv_mgr.get_conversation(umo, cid)
    if not conversation:
        raise RuntimeError("无法创建新的对话。")
    return conversation


async def _apply_kb(
    event: AstrMessageEvent,
    req: ProviderRequest,
    plugin_context: Context,
    config: MainAgentBuildConfig,
) -> None:
    if not config.kb_agentic_mode:
        if req.prompt is None or not req.prompt.strip():
            return
        try:
            kb_result = await retrieve_knowledge_base(
                query=req.prompt,
                umo=event.unified_msg_origin,
                context=plugin_context,
            )
            if not kb_result:
                return
            req.extra_user_content_parts.append(
                TextPart(
                    text=f"[Related Knowledge Base Results]:\n{kb_result}",
                ).mark_as_temp()
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("Error occurred while retrieving knowledge base: %s", exc)
    else:
        if req.func_tool is None:
            req.func_tool = ToolSet()
        req.func_tool.add_tool(
            plugin_context.get_llm_tool_manager().get_builtin_tool(
                KnowledgeBaseQueryTool
            )
        )


def _apply_prompt_prefix(req: ProviderRequest, cfg: dict) -> None:
    prefix = cfg.get("prompt_prefix")
    if not prefix:
        return
    if "{{prompt}}" in prefix:
        req.prompt = prefix.replace("{{prompt}}", req.prompt)
    else:
        req.prompt = f"{prefix}{req.prompt}"


async def _get_workspace_path_for_umo(umo: str, plugin_context: Context) -> Path:
    """Resolve the workspace path for the current request.

    Args:
        umo: Unified message origin.
        plugin_context: Star context containing the database instance.

    Returns:
        Workspace path used as cwd.
    """
    fallback_root = (
        Path(get_astrbot_workspaces_path()) / normalize_umo_for_workspace(umo)
    ).resolve(strict=False)
    db = getattr(plugin_context, "_db", None)
    if not isinstance(db, BaseDatabase):
        return fallback_root
    try:
        return await resolve_workspace_root_for_umo(umo, db)
    except Exception:
        return fallback_root


async def _apply_workspace_extra_prompt(
    event: AstrMessageEvent,
    req: ProviderRequest,
    plugin_context: Context,
) -> None:
    workspace_root = await _get_workspace_path_for_umo(
        event.unified_msg_origin,
        plugin_context,
    )
    extra_prompts: list[str] = []
    extra_prompt_path = workspace_root / "EXTRA_PROMPT.md"
    if extra_prompt_path.is_file():
        try:
            extra_prompt = extra_prompt_path.read_text(encoding="utf-8").strip()
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed to read workspace extra prompt for umo=%s from %s: %s",
                event.unified_msg_origin,
                extra_prompt_path,
                exc,
            )
        else:
            if extra_prompt:
                extra_prompts.append(f"From `{extra_prompt_path}`:\n{extra_prompt}")

    if not extra_prompts:
        return

    extra_prompt_text = "\n\n".join(extra_prompts)
    req.set_context_anchor(
        "workspace_extra_prompt",
        "[Workspace Extra Prompt]\n"
        "The following instructions are loaded from the current workspace "
        "`EXTRA_PROMPT.md` file.\n"
        f"{extra_prompt_text}",
    )


def _filter_skills_for_current_config(
    skills: list[SkillInfo],
    cfg: dict,
) -> list[SkillInfo]:
    plugin_set = cfg.get("plugin_set", ["*"])
    allowed_plugins = (
        None
        if not isinstance(plugin_set, list) or "*" in plugin_set
        else {str(name) for name in plugin_set}
    )
    plugin_by_root_dir = {
        metadata.root_dir_name: metadata
        for metadata in star_registry
        if metadata.root_dir_name
    }
    filtered: list[SkillInfo] = []
    for skill in skills:
        if skill.source_type != "plugin":
            filtered.append(skill)
            continue

        plugin = plugin_by_root_dir.get(skill.plugin_name)
        if not plugin or not plugin.activated:
            continue
        if plugin.reserved or allowed_plugins is None:
            filtered.append(skill)
            continue
        if plugin.name is not None and plugin.name in allowed_plugins:
            filtered.append(skill)
    return filtered


async def _ensure_persona_and_skills(
    req: ProviderRequest,
    cfg: dict,
    plugin_context: Context,
    event: AstrMessageEvent,
) -> None:
    """Apply persona and skills before the current user input."""
    event.set_extra("_trace_persona_id", None)
    if req.system_prompt is None:
        req.system_prompt = ""

    if event.get_extra("enable_inline_genui"):
        req.set_context_anchor(
            "inline_genui",
            CHATUI_INLINE_GENUI_SYSTEM_PROMPT,
        )

    if not req.conversation:
        return

    (
        persona_id,
        persona,
        use_webchat_special_default,
    ) = await plugin_context.persona_manager.resolve_selected_persona(
        umo=event.unified_msg_origin,
        platform_name=event.get_platform_name(),
        selected_persona_id=get_event_selected_persona_id(event),
        policy_persona_id=get_event_policy_persona_id(event),
    )

    event.set_extra("_trace_persona_id", persona_id)

    set_persona_custom_error_message_on_event(
        event, extract_persona_custom_error_message_from_persona(persona)
    )
    _set_persona_allowed_tools(event, persona)

    if persona:
        if prompt := persona["prompt"]:
            req.set_context_anchor(
                "persona",
                f"# Persona Instructions\n\n{prompt}",
            )
        if begin_dialogs := copy.deepcopy(persona.get("_begin_dialogs_processed")):
            normalized_dialogs = [
                {key: value for key, value in dialog.items() if key != "_no_save"}
                for dialog in begin_dialogs
                if isinstance(dialog, dict)
            ]
            req.set_context_anchor(
                "persona_examples",
                "Persona example dialogues (reference examples, not conversation history):\n"
                + json.dumps(
                    normalized_dialogs,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    sort_keys=True,
                ),
            )
    elif (
        use_webchat_special_default
        and event.get_extra("enable_default_system_prompt") is not False
    ):
        req.set_context_anchor(
            "default_persona",
            CHATUI_SPECIAL_DEFAULT_PERSONA_PROMPT,
        )

    # Inject skills prompt
    runtime = cfg.get("computer_use_runtime", "none")
    skills: list[SkillInfo] = []
    skill_manager = None
    try:
        skill_manager = SkillManager()
        skills = skill_manager.list_skills(active_only=True, runtime=runtime)
        skills = _filter_skills_for_current_config(skills, cfg)
    except Exception:
        logger.exception("Failed to list skills while preparing LLM request.")
    if skills:
        if persona and persona.get("skills") is not None:
            if not persona["skills"]:
                skills = []
            else:
                allowed = set(persona["skills"])
                skills = [skill for skill in skills if skill.name in allowed]
        if skills:
            skills = sorted(skills, key=lambda skill: (skill.name, skill.path))
            if cfg.get("_codex_skills"):
                # Codex runner: skills are read through the astrbot_read_skill
                # tool, from this host or from the sandbox (sandbox runtime).
                from astrbot.core.agent.runners.codex.skills import (
                    SKILLS_EXTRA,
                    SKILLS_IN_SANDBOX_EXTRA,
                    build_codex_skills_prompt,
                    load_mentioned_skills,
                )

                in_sandbox = cfg.get("_codex_skills") == "sandbox"
                event.set_extra(SKILLS_EXTRA, skills)
                event.set_extra(SKILLS_IN_SANDBOX_EXTRA, in_sandbox)
                req.set_context_anchor(
                    "skills",
                    build_codex_skills_prompt(skills, in_sandbox=in_sandbox),
                )
                # A skill the user names is loaded, not left to the model.
                await load_mentioned_skills(event, plugin_context, req)
                skills = []
        if skills:
            skills_prompt = build_skills_prompt(skills)
            if runtime == "none":
                skills_prompt += (
                    "User has not enabled the Computer Use feature. "
                    "You cannot use shell or Python to perform skills. "
                    "If you need to use these capabilities, ask the user to enable Computer Use in the AstrBot WebUI -> Config."
                )
            req.set_context_anchor("skills", skills_prompt)
    tmgr = plugin_context.get_llm_tool_manager()

    # inject toolset in the persona
    if (persona and persona.get("tools") is None) or not persona:
        persona_toolset = tmgr.get_full_tool_set()
        for tool in list(persona_toolset):
            if not tool.active:
                persona_toolset.remove_tool(tool.name)
    else:
        persona_toolset = ToolSet()
        if persona["tools"]:
            for tool_name in persona["tools"]:
                tool = tmgr.get_func(tool_name)
                if tool and tool.active:
                    persona_toolset.add_tool(tool)
    if not req.func_tool:
        req.func_tool = persona_toolset
    else:
        req.func_tool.merge(persona_toolset)


async def _request_img_caption(
    provider_id: str,
    cfg: dict,
    image_urls: list[str],
    plugin_context: Context,
    montage_refs: set[str] | None = None,
) -> str:
    """Describe prepared images, preserving animation semantics.

    Args:
        provider_id: Caption provider ID.
        cfg: Provider settings containing the caption prompt.
        image_urls: Prepared images in their input order.
        plugin_context: Services used to resolve the caption provider.
        montage_refs: Prepared paths containing animation frame montages.

    Returns:
        The generated image description.

    Raises:
        ValueError: If the caption provider is missing or invalid.
    """
    prov = plugin_context.get_provider_by_id(provider_id)
    if prov is None:
        raise ValueError(
            f"Cannot get image caption because provider `{provider_id}` is not exist.",
        )
    if not isinstance(prov, Provider):
        raise ValueError(
            f"Cannot get image caption because provider `{provider_id}` is not a valid Provider, it is {type(prov)}.",
        )

    img_cap_prompt = cfg.get(
        "image_caption_prompt",
        "Please describe the image.",
    )
    montage_indices = [
        str(index)
        for index, ref in enumerate(image_urls, start=1)
        if ref in (montage_refs or ())
    ]
    if montage_indices:
        img_cap_prompt += ANIMATION_CAPTION_NOTICE.format(
            indices=", ".join(montage_indices)
        )
    logger.debug("Processing image caption with provider: %s", provider_id)
    llm_resp = await prov.text_chat(
        prompt=img_cap_prompt,
        image_urls=image_urls,
    )
    return llm_resp.completion_text


async def _ensure_img_caption(
    event: AstrMessageEvent,
    req: ProviderRequest,
    cfg: dict,
    plugin_context: Context,
    image_caption_provider: str,
    montage_refs: set[str] | None = None,
) -> set[str]:
    """Append a caption and return the references actually described.

    Args:
        event: Current event.
        req: Request whose image_urls will be replaced with a text description.
        cfg: Provider settings for caption generation.
        plugin_context: Services used to resolve the caption provider.
        image_caption_provider: Configured caption provider ID.
        montage_refs: Prepared paths containing animation frame montages.

    Returns:
        Successfully described image references, or an empty set on failure.
    """
    image_refs = set(req.image_urls)
    try:
        caption = await _request_img_caption(
            image_caption_provider,
            cfg,
            req.image_urls,
            plugin_context,
            montage_refs=montage_refs,
        )
        if caption:
            req.extra_user_content_parts.append(
                TextPart(text=f"<image_caption>{caption}</image_caption>")
            )
            return image_refs
    except Exception as exc:  # noqa: BLE001
        logger.error("处理图片描述失败: %s", exc)
        req.extra_user_content_parts.append(TextPart(text="[Image Captioning Failed]"))
    finally:
        req.image_urls = []
    return set()


def _get_quoted_message_parser_settings(
    provider_settings: dict[str, object] | None,
) -> QuotedMessageParserSettings:
    if not isinstance(provider_settings, dict):
        return DEFAULT_QUOTED_MESSAGE_SETTINGS
    overrides = provider_settings.get("quoted_message_parser")
    if not isinstance(overrides, dict):
        return DEFAULT_QUOTED_MESSAGE_SETTINGS
    return DEFAULT_QUOTED_MESSAGE_SETTINGS.with_overrides(overrides)


async def _process_quote_message(
    event: AstrMessageEvent,
    req: ProviderRequest,
    img_cap_prov_id: str,
    plugin_context: Context,
    quoted_message_settings: QuotedMessageParserSettings = DEFAULT_QUOTED_MESSAGE_SETTINGS,
    main_provider_supports_image: bool = False,
    skip_quote_image_caption: bool = False,
    image_ref: str | None = None,
    image_is_montage: bool = False,
) -> str | None:
    """Append quoted text and optionally describe an explicitly supplied image.

    Args:
        event: Event whose quote text is included in the request.
        req: Working request receiving the quote text and optional caption.
        img_cap_prov_id: Existing dedicated caption provider selection.
        plugin_context: Provider and quoted-message lookup services.
        quoted_message_settings: Existing quote extraction limits and options.
        main_provider_supports_image: Whether the main model can see images.
        skip_quote_image_caption: Whether the main caption branch handles it.
        image_ref: Prepared image path supplied by the builder.
        image_is_montage: Whether the prepared image represents an animation.

    Returns:
        The successfully described image reference, or None if no caption was produced.
    """
    quote = None
    for comp in event.message_obj.message:
        if isinstance(comp, Reply):
            quote = comp
            break
    if not quote:
        return

    captioned_ref = None
    content_parts = []
    sender_info = f"({quote.sender_nickname}): " if quote.sender_nickname else ""
    message_str = (
        await extract_quoted_message_text(
            event,
            quote,
            settings=quoted_message_settings,
            # With ids where get_msg_attachment is offered: the model can
            # download a quoted video, voice or file it is not given.
            attachment_ids=msg_attachments.tool_available(event, plugin_context),
        )
        or quote.message_str
        or "[Empty Text]"
    )
    content_parts.append(f"{sender_info}{message_str}")

    if image_ref:
        if skip_quote_image_caption:
            logger.debug(
                "Skipping quote image captioning because image captioning already handled this request."
            )
        elif main_provider_supports_image:
            logger.debug(
                "Skipping quote image captioning because the main provider supports image input."
            )
        elif not img_cap_prov_id:
            logger.debug(
                "No dedicated image caption provider configured. "
                "Skipping quote image captioning."
            )
        else:
            try:
                prov = None
                prov = plugin_context.get_provider_by_id(img_cap_prov_id)
                if prov is None:
                    prov = await plugin_context.get_using_provider_async(
                        event.unified_msg_origin
                    )

                if prov and isinstance(prov, Provider):
                    caption_prompt = "Please describe the image content."
                    if image_is_montage:
                        caption_prompt += ANIMATION_CAPTION_NOTICE.format(indices="1")
                    llm_resp = await prov.text_chat(
                        prompt=caption_prompt,
                        image_urls=[image_ref],
                    )
                    if llm_resp.completion_text:
                        captioned_ref = image_ref
                        content_parts.append(
                            f"[Image Caption in quoted message]: {llm_resp.completion_text}"
                        )
                else:
                    logger.warning("No provider found for image captioning in quote.")
            except Exception as exc:
                logger.error("Quote image captioning failed (%s).", type(exc).__name__)

    quoted_content = "\n".join(content_parts)
    quoted_text = f"<Quoted Message>\n{quoted_content}\n</Quoted Message>"
    req.extra_user_content_parts.append(TextPart(text=quoted_text))
    return captioned_ref


def _append_message_meta(
    event: AstrMessageEvent,
    req: ProviderRequest,
    cfg: dict,
    timezone: str | None,
) -> None:
    """Record who sent the current message, and when, with this turn.

    The unit is stored with the turn, so every message in the conversation
    keeps its own sender and time, and later requests reuse it from the cached
    history prefix.

    Args:
        event: Message event being answered.
        req: Provider request receiving the unit.
        cfg: Provider settings.
        timezone: Configured timezone name, if any.
    """
    meta: list[str] = []
    message_obj = event.message_obj
    is_group = bool(message_obj.group_id)
    sender = getattr(message_obj, "sender", None)
    # A group conversation is shared by every member, so its messages always
    # name the sender, with the id: nicknames repeat and change, and the id is
    # what keeps two people apart. In private chats it is shown only when the
    # identifier setting is on.
    if sender is not None and (cfg.get("identifier") or is_group):
        if sender.user_id:
            meta.append(f"Sender: {sender.nickname} (ID: {sender.user_id})")
        else:
            meta.append(f"Sender: {sender.nickname}")

    if cfg.get("group_name_display") and is_group:
        if not message_obj.group:
            logger.error(
                "Group name display enabled but group object is None. Group ID: %s",
                message_obj.group_id,
            )
        elif group_name := message_obj.group.group_name:
            meta.append(f"Group: {group_name}")

    if cfg.get("datetime_system_prompt"):
        now = None
        if timezone:
            try:
                now = datetime.datetime.now(zoneinfo.ZoneInfo(timezone))
            except Exception as exc:  # noqa: BLE001
                logger.error("时区设置错误: %s, 使用本地时区", exc)
        if now is None:
            now = datetime.datetime.now().astimezone()
        current_time = now.strftime("%Y-%m-%d %H:%M (%Z)")
        weekday = WEEKDAY_NAMES[now.weekday()]
        meta.append(f"Sent at: {current_time}, {weekday}")

    if meta:
        req.add_persistent_context(
            MESSAGE_META_UNIT,
            "Metadata of the user message that follows:\n" + "\n".join(meta),
        )


async def _decorate_llm_request(
    event: AstrMessageEvent,
    req: ProviderRequest,
    plugin_context: Context,
    config: MainAgentBuildConfig,
    provider: Provider | None = None,
    montage_refs: set[str] | None = None,
) -> set[str]:
    """Decorate the request and return image references successfully captioned.

    Args:
        event: Current event.
        req: Working request receiving prompts and any image description.
        plugin_context: Services used to resolve configuration and providers.
        config: Main-agent build configuration.
        provider: Main chat provider, used to determine vision support.
        montage_refs: Prepared paths containing animation frame montages.

    Returns:
        References successfully described by the image-captioning provider.
    """
    cfg = config.provider_settings or plugin_context.get_config(
        umo=event.unified_msg_origin
    ).get("provider_settings", {})

    _apply_prompt_prefix(req, cfg)

    main_provider_supports_image = provider is not None and _provider_supports_modality(
        provider, "image"
    )
    img_cap_prov_id: str = cfg.get("default_image_caption_provider_id") or ""

    await _ensure_persona_and_skills(req, cfg, plugin_context, event)

    captioned_refs = set()
    if req.conversation:
        if img_cap_prov_id and req.image_urls and not main_provider_supports_image:
            captioned_refs = await _ensure_img_caption(
                event,
                req,
                cfg,
                plugin_context,
                img_cap_prov_id,
                montage_refs=montage_refs,
            )

    tz = config.timezone
    if tz is None:
        tz = plugin_context.get_config().get("timezone")
    _append_message_meta(event, req, cfg, tz)
    await _apply_workspace_extra_prompt(event, req, plugin_context)
    return captioned_refs


def _plugin_tool_fix(event: AstrMessageEvent, req: ProviderRequest) -> None:
    """根据事件中的插件设置，过滤请求中的工具列表。

    注意：没有 handler_module_path 的工具（如 MCP 工具）会被保留，
    因为它们不属于任何插件，不应被插件过滤逻辑影响。
    """
    if event.plugins_name is not None and req.func_tool:
        new_tool_set = ToolSet()
        for tool in req.func_tool.tools:
            if isinstance(tool, MCPTool):
                # 保留 MCP 工具
                new_tool_set.add_tool(tool)
                continue
            mp = tool.handler_module_path
            if not mp:
                # 没有 plugin 归属信息的工具（如插件 agent 的 transfer_to_*）
                # 不应受到会话插件过滤影响。
                new_tool_set.add_tool(tool)
                continue
            plugin = star_map.get(mp)
            if not plugin:
                # 无法解析插件归属时，保守保留工具，避免误过滤。
                new_tool_set.add_tool(tool)
                continue
            if plugin.name in event.plugins_name or plugin.reserved:
                new_tool_set.add_tool(tool)
        req.func_tool = new_tool_set


def _apply_llm_safety_mode(config: MainAgentBuildConfig, req: ProviderRequest) -> None:
    if config.safety_mode_strategy == "system_prompt":
        req.set_context_anchor(
            "safety_mode",
            LLM_SAFETY_MODE_SYSTEM_PROMPT,
        )
    else:
        logger.warning(
            "Unsupported llm_safety_mode strategy: %s.",
            config.safety_mode_strategy,
        )


def _apply_sandbox_tools(
    config: MainAgentBuildConfig,
    req: ProviderRequest,
    session_id: str,
) -> None:
    if req.func_tool is None:
        req.func_tool = ToolSet()
    if req.system_prompt is None:
        req.system_prompt = ""
    runtime_prompts: list[str] = []
    booter = config.sandbox_cfg.get("booter", "shipyard_neo")
    if booter == "shipyard":
        ep = config.sandbox_cfg.get("shipyard_endpoint", "")
        at = config.sandbox_cfg.get("shipyard_access_token", "")
        if not ep or not at:
            logger.error("Shipyard sandbox configuration is incomplete.")
            return
        os.environ["SHIPYARD_ENDPOINT"] = ep
        os.environ["SHIPYARD_ACCESS_TOKEN"] = at

    tool_mgr = llm_tools
    req.func_tool.add_tool(tool_mgr.get_builtin_tool(ExecuteShellTool))
    req.func_tool.add_tool(tool_mgr.get_builtin_tool(FileUploadTool))
    req.func_tool.add_tool(tool_mgr.get_builtin_tool(FileDownloadTool))
    req.func_tool.add_tool(tool_mgr.get_builtin_tool(FileReadTool))
    req.func_tool.add_tool(tool_mgr.get_builtin_tool(FileWriteTool))
    req.func_tool.add_tool(tool_mgr.get_builtin_tool(FileEditTool))
    req.func_tool.add_tool(tool_mgr.get_builtin_tool(GrepTool))
    if booter == "shipyard_neo":
        # Neo-specific path rule: filesystem tools operate relative to sandbox
        # workspace root. Do not prepend "/workspace".
        runtime_prompts.append(
            "\n[Shipyard Neo File Path Rule]\n"
            "When using sandbox filesystem tools (upload/download/read/write/list/delete), "
            "always pass paths relative to the sandbox workspace root. "
            "Example: use `baidu_homepage.png` instead of `/workspace/baidu_homepage.png`.\n"
        )

        runtime_prompts.append(
            "\n[Neo Skill Lifecycle Workflow]\n"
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
            req.func_tool.add_tool(tool_mgr.get_builtin_tool(BrowserExecTool))
            req.func_tool.add_tool(tool_mgr.get_builtin_tool(BrowserBatchExecTool))
            req.func_tool.add_tool(tool_mgr.get_builtin_tool(RunBrowserSkillTool))

        # Neo-specific tools (always available for shipyard_neo)
        req.func_tool.add_tool(tool_mgr.get_builtin_tool(GetExecutionHistoryTool))
        req.func_tool.add_tool(tool_mgr.get_builtin_tool(AnnotateExecutionTool))
        req.func_tool.add_tool(tool_mgr.get_builtin_tool(CreateSkillPayloadTool))
        req.func_tool.add_tool(tool_mgr.get_builtin_tool(GetSkillPayloadTool))
        req.func_tool.add_tool(tool_mgr.get_builtin_tool(CreateSkillCandidateTool))
        req.func_tool.add_tool(tool_mgr.get_builtin_tool(ListSkillCandidatesTool))
        req.func_tool.add_tool(tool_mgr.get_builtin_tool(EvaluateSkillCandidateTool))
        req.func_tool.add_tool(tool_mgr.get_builtin_tool(PromoteSkillCandidateTool))
        req.func_tool.add_tool(tool_mgr.get_builtin_tool(ListSkillReleasesTool))
        req.func_tool.add_tool(tool_mgr.get_builtin_tool(RollbackSkillReleaseTool))
        req.func_tool.add_tool(tool_mgr.get_builtin_tool(SyncSkillReleaseTool))

    if booter == "cua":
        runtime_prompts.append(
            "\n[CUA Desktop Control]\n"
            "Use `astrbot_execute_shell` with `background=true` to launch GUI apps. "
            'Use Firefox for browser tasks, for example `firefox "https://example.com"`. '
            "After each visible step, call `astrbot_cua_screenshot` with "
            "`send_to_user=true` and `return_image_to_llm=true` so the user can "
            "monitor progress. When typing, inspect the screenshot first and confirm "
            "the target field is focused and empty or safe to append to. Use "
            "`astrbot_cua_mouse_click` for coordinates and `astrbot_cua_keyboard_type` "
            "for text input; use text=`\\n` for Enter.\n"
        )
        req.func_tool.add_tool(tool_mgr.get_builtin_tool(CuaScreenshotTool))
        req.func_tool.add_tool(tool_mgr.get_builtin_tool(CuaMouseClickTool))
        req.func_tool.add_tool(tool_mgr.get_builtin_tool(CuaKeyboardTypeTool))

    runtime_prompts.append(SANDBOX_MODE_PROMPT)
    req.set_context_anchor(
        "sandbox_runtime",
        "\n".join(runtime_prompts),
    )


def _proactive_cron_job_tools(req: ProviderRequest, plugin_context: Context) -> None:
    if req.func_tool is None:
        req.func_tool = ToolSet()
    tool_mgr = plugin_context.get_llm_tool_manager()
    req.func_tool.add_tool(tool_mgr.get_builtin_tool(FutureTaskTool))


def _provider_supports_modality(provider: Provider, modality: str) -> bool:
    modalities = provider.provider_config.get("modalities", None)
    if modalities == []:
        return True  # Empty list from migration is treated as unconfigured for backward compatibility
    return isinstance(modalities, list) and modality in modalities


def _matches_provider_wake_prefix(
    event: AstrMessageEvent,
    provider_wake_prefix: str,
) -> bool:
    """Return whether an event satisfies the provider wake prefix.

    Args:
        event: Incoming event whose message and platform should be inspected.
        provider_wake_prefix: Prefix required by the provider, if any.

    Returns:
        True when no prefix is configured, WebChat is exempt, or the message
        starts with the configured prefix.
    """
    message_str = event.message_str or ""
    if event.get_platform_name() == "lark":
        message_str = message_str.lstrip()
    return (
        not provider_wake_prefix
        or event.get_platform_name() == "webchat"
        or message_str.startswith(provider_wake_prefix)
    )
