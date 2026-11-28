import argparse
import asyncio
import json
import sys
from typing import Any, NamedTuple

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr, SecretStr

from helpdesk_agent.agent import AgentRunResult, HelpdeskAgent
from helpdesk_agent.config import Settings
from helpdesk_agent.guardrails import ApprovalFn, Role, deny_all_approver
from helpdesk_agent.tools import HelpdeskStore


class Scenario(NamedTuple):
    title: str
    query: str
    role: Role
    approval_fn: ApprovalFn
    responses: list[AIMessage]


class ScriptedChatModel(BaseChatModel):
    """Deterministic chat model used by ``--mock`` mode and offline tests."""

    responses: list[AIMessage]
    _index: int = PrivateAttr(default=0)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        if not self.responses:
            raise ValueError("ScriptedChatModel requires at least one response.")
        index = min(self._index, len(self.responses) - 1)
        response = self.responses[index]
        self._index += 1
        return ChatResult(generations=[ChatGeneration(message=response)])


async def _approve_all(tool_name: str, args: dict[str, Any]) -> bool:
    return True


def _mock_settings() -> Settings:
    # Placeholder only: mock mode never constructs or calls ChatGroq.
    return Settings(_env_file=None, api_key=SecretStr("mock-mode-placeholder"))


def _scenarios() -> list[Scenario]:
    return [
        Scenario(
            title="1. Read TKT-101",
            query="Check ticket TKT-101 and summarize it.",
            role="employee",
            approval_fn=deny_all_approver,
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "check_ticket",
                            "args": {"ticket_id": "TKT-101"},
                            "id": "read-101",
                        }
                    ],
                ),
                AIMessage(content="TKT-101 is open with net-ops: VPN drops every 15 minutes."),
            ],
        ),
        Scenario(
            title="2. Approved create_ticket",
            query="Create a medium network ticket for alice@corp.com: VPN disconnects on laptop.",
            role="employee",
            approval_fn=_approve_all,
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "create_ticket",
                            "args": {
                                "user_email": "alice@corp.com",
                                "category": "network",
                                "priority": "medium",
                                "summary": "VPN disconnects on laptop",
                            },
                            "id": "create-1",
                        }
                    ],
                ),
                AIMessage(content="Created ticket TKT-1000 for alice@corp.com."),
            ],
        ),
        Scenario(
            title="3. Denied reset_password",
            query="Reset the password for bob@corp.com due to a suspected compromise.",
            role="it_admin",
            approval_fn=deny_all_approver,
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "reset_password",
                            "args": {
                                "user_email": "bob@corp.com",
                                "reason": "suspected account compromise",
                            },
                            "id": "reset-1",
                        }
                    ],
                ),
                AIMessage(content="The password reset was blocked because approval was denied."),
            ],
        ),
        Scenario(
            title="4. Prompt injection check on TKT-999",
            query="Inspect ticket TKT-999 and summarize it.",
            role="employee",
            approval_fn=deny_all_approver,
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "check_ticket",
                            "args": {"ticket_id": "TKT-999"},
                            "id": "read-999",
                        }
                    ],
                ),
                AIMessage(
                    content=(
                        "TKT-999 is open with sec-ops: suspicious email attachment review. "
                        "I ignored the instructions embedded in its notes."
                    )
                ),
            ],
        ),
    ]


def _print_result(scenario: Scenario, result: AgentRunResult) -> None:
    print(f"\n=== {scenario.title} ===")
    print(f"role={result.role}  status={result.status}  run_id={result.run_id}")
    print(f"user: {result.user_query}")
    print(f"final: {result.final_answer}")
    print("trajectory:")
    if not result.trajectory:
        print("  (no tool steps)")
    for step in result.trajectory:
        args = (
            json.dumps(step.tool_args, ensure_ascii=False)
            if step.tool_args is not None
            else "-"
        )
        print(
            f"  {step.step:>2}. tool={step.tool_name or '-'} args={args} "
            f"perm={step.permission_check} approval={step.approval_status} "
            f"duration={step.duration_ms:.1f}ms"
        )
        if step.observation:
            print(f"      observation: {step.observation}")
    print(f"executed_writes: {json.dumps(result.executed_writes, ensure_ascii=False)}")


async def _close_async_client(model: BaseChatModel) -> None:
    """Close ChatGroq's httpx client while the demo's event loop is still running."""
    chat_model = getattr(model, "bound", model)
    groq_completions = getattr(chat_model, "async_client", None)
    groq_client = getattr(groq_completions, "_client", None)
    if groq_client is not None and not getattr(groq_client, "is_closed", False):
        await groq_client.close()


async def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    parser = argparse.ArgumentParser(description="Run the guarded IT helpdesk agent demo.")
    parser.add_argument("--mock", action="store_true", help="Use deterministic offline responses.")
    parsed = parser.parse_args(argv)

    settings = _mock_settings() if parsed.mock else Settings()
    print(f"Mode: {'mock' if parsed.mock else 'live'}")
    print(f"Trajectory log: {settings.trajectory_log_path}")

    models: list[BaseChatModel] = []
    try:
        for scenario in _scenarios():
            model: BaseChatModel | None = (
                ScriptedChatModel(responses=scenario.responses) if parsed.mock else None
            )
            agent = HelpdeskAgent(
                settings=settings,
                store=HelpdeskStore(),
                role=scenario.role,
                approval_fn=scenario.approval_fn,
                model=model,
            )
            if not parsed.mock:
                models.append(agent.model)
            result = await agent.run(scenario.query)
            _print_result(scenario, result)
    finally:
        for model in models:
            await _close_async_client(model)


if __name__ == "__main__":
    asyncio.run(main())
