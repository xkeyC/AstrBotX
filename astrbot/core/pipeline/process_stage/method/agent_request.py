from collections.abc import AsyncGenerator
from contextlib import aclosing

from astrbot.core.config.agent_runner import normalize_agent_runner
from astrbot.core.platform.astr_message_event import AstrMessageEvent

from ...context import PipelineContext
from ...stage import Stage
from .agent_sub_stages.internal import InternalAgentSubStage


class AgentRequestSubStage(Stage):
    """Fork: the runner is chosen by ``agent_runner.runner_type`` (upstream:
    ``agent.runtime``); Codex and the third-party runners share one stage."""

    async def initialize(self, ctx: PipelineContext) -> None:
        self.ctx = ctx
        self.config = ctx.astrbot_config

        agent_runner = normalize_agent_runner(self.config.get("agent_runner"))
        self.config["agent_runner"] = agent_runner
        if agent_runner["runner_type"] == "local":
            self.agent_sub_stage = InternalAgentSubStage()
        else:
            from .agent_sub_stages.third_party import ThirdPartyAgentSubStage

            self.agent_sub_stage = ThirdPartyAgentSubStage()
        await self.agent_sub_stage.initialize(ctx)

    async def process(self, event: AstrMessageEvent) -> AsyncGenerator[None, None]:
        # The session's effective configuration, overrides included.
        config = self.ctx.plugin_manager.context.get_config(
            umo=event.unified_msg_origin
        )
        if not config["provider_settings"]["enable"]:
            return

        provider_wake_prefix = config["provider_settings"]["wake_prefix"]
        for prefix in config["wake_prefix"]:
            if provider_wake_prefix.startswith(prefix):
                provider_wake_prefix = provider_wake_prefix[len(prefix) :]

        runner_type = config.get("agent_runner", {}).get("runner_type", "local")
        event.trace.record(
            "agent_start",
            kind="agent",
            status="running",
            runner_type=runner_type,
            provider_wake_prefix=provider_wake_prefix,
        )
        try:
            async with aclosing(
                self.agent_sub_stage.process(event, provider_wake_prefix)
            ) as responses:
                async for resp in responses:
                    yield resp
        except BaseException as exc:
            event.trace.record(
                "agent_end",
                kind="agent",
                status="error",
                error=str(exc),
                runner_type=runner_type,
            )
            raise
        else:
            event.trace.record(
                "agent_end",
                kind="agent",
                status="success",
                runner_type=runner_type,
            )
