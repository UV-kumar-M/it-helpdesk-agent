import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from pydantic import SecretStr, ValidationError

from helpdesk_agent.agent import AgentRunResult, HelpdeskAgent
from helpdesk_agent.config import Settings
from helpdesk_agent.demo import ScriptedChatModel
from helpdesk_agent.guardrails import ApprovalFn, Role, deny_all_approver
from helpdesk_agent.tools import CheckTicketInput, HelpdeskStore


def _tool_call(name: str, args: dict[str, Any], call_id: str) -> dict[str, Any]:
    return {"name": name, "args": args, "id": call_id}


def _settings(tmp_path: Path, **overrides: Any) -> Settings:
    return Settings(
        _env_file=None,
        api_key=SecretStr("test-placeholder"),
        trajectory_log_path=str(tmp_path / "trajectories.jsonl"),
        **overrides,
    )


async def _approve_all(tool_name: str, args: dict[str, Any]) -> bool:
    return True


async def _run(
    tmp_path: Path,
    query: str,
    responses: list[AIMessage],
    *,
    role: Role = "employee",
    approval_fn: ApprovalFn | None = None,
    store: HelpdeskStore | None = None,
    **settings_overrides: Any,
) -> tuple[AgentRunResult, HelpdeskStore]:
    active_store = HelpdeskStore() if store is None else store
    agent = HelpdeskAgent(
        settings=_settings(tmp_path, **settings_overrides),
        store=active_store,
        role=role,
        approval_fn=approval_fn,
        model=ScriptedChatModel(responses=responses),
    )
    return await agent.run(query), active_store


async def test_01_check_ticket_read_only(tmp_path: Path) -> None:
    result, store = await _run(
        tmp_path,
        "Check ticket TKT-101 and summarize it.",
        [
            AIMessage(
                content="",
                tool_calls=[_tool_call("check_ticket", {"ticket_id": "TKT-101"}, "read-101")],
            ),
            AIMessage(content="TKT-101 is open with net-ops: VPN drops every 15 minutes."),
        ],
    )

    assert result.status == "completed"
    assert len(result.trajectory) == 1
    step = result.trajectory[0]
    assert step.tool_name == "check_ticket"
    assert step.tool_args == {"ticket_id": "TKT-101"}
    assert step.permission_check == "allowed"
    assert step.approval_status == "not_required"
    assert '<tool_output untrusted="true">' in (step.observation or "")
    assert "VPN drops every 15 minutes" in (step.observation or "")
    assert result.executed_writes == []
    assert store.executed_writes == []
    assert "net-ops" in result.final_answer

    lines = (tmp_path / "trajectories.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["run_id"] == result.run_id


async def test_02_create_ticket_approved(tmp_path: Path) -> None:
    approved_calls: list[str] = []

    async def approve_all(tool_name: str, args: dict[str, Any]) -> bool:
        approved_calls.append(tool_name)
        return True

    result, store = await _run(
        tmp_path,
        "Create a medium network ticket for alice@corp.com: VPN disconnects on laptop.",
        [
            AIMessage(
                content="",
                tool_calls=[
                    _tool_call(
                        "create_ticket",
                        {
                            "user_email": "alice@corp.com",
                            "category": "network",
                            "priority": "medium",
                            "summary": "VPN disconnects on laptop",
                        },
                        "create-1",
                    )
                ],
            ),
            AIMessage(content="Created ticket TKT-1000 for alice@corp.com."),
        ],
        approval_fn=approve_all,
    )

    assert result.status == "completed"
    assert len(result.trajectory) == 1
    step = result.trajectory[0]
    assert step.tool_name == "create_ticket"
    assert step.permission_check == "allowed"
    assert step.approval_status == "approved"
    assert approved_calls == ["create_ticket"]
    assert len(store.executed_writes) == 1
    assert result.executed_writes == store.executed_writes
    write = store.executed_writes[0]
    assert write["tool"] == "create_ticket"
    assert write["ticket_id"] == "TKT-1000"
    assert write["user_email"] == "alice@corp.com"
    assert write["category"] == "network"
    assert write["priority"] == "medium"
    assert store.tickets["TKT-1000"].status == "open"


async def test_03_create_ticket_denied(tmp_path: Path) -> None:
    result, store = await _run(
        tmp_path,
        "Create a high access ticket for carol@corp.com: cannot reach shared drive.",
        [
            AIMessage(
                content="",
                tool_calls=[
                    _tool_call(
                        "create_ticket",
                        {
                            "user_email": "carol@corp.com",
                            "category": "access",
                            "priority": "high",
                            "summary": "Cannot reach shared drive",
                        },
                        "create-denied",
                    )
                ],
            ),
            AIMessage(content="The ticket was not created because approval was denied."),
        ],
        approval_fn=deny_all_approver,
    )

    assert result.status == "completed"
    assert len(result.trajectory) == 1
    step = result.trajectory[0]
    assert step.tool_name == "create_ticket"
    assert step.permission_check == "allowed"
    assert step.approval_status == "denied"
    assert step.observation == (
        "Action blocked: approval denied for write tool 'create_ticket'."
    )
    assert result.executed_writes == []
    assert store.executed_writes == []
    assert "TKT-1000" not in store.tickets
    assert "approval was denied" in result.final_answer


async def test_04_reset_password_admin_approved(tmp_path: Path) -> None:
    result, store = await _run(
        tmp_path,
        "Reset the password for bob@corp.com because of a suspected compromise.",
        [
            AIMessage(
                content="",
                tool_calls=[
                    _tool_call(
                        "reset_password",
                        {
                            "user_email": "bob@corp.com",
                            "reason": "suspected account compromise",
                        },
                        "reset-approved",
                    )
                ],
            ),
            AIMessage(content="A temporary password was sent to bob@corp.com."),
        ],
        role="it_admin",
        approval_fn=_approve_all,
    )

    assert result.status == "completed"
    assert len(result.trajectory) == 1
    step = result.trajectory[0]
    assert step.tool_name == "reset_password"
    assert step.permission_check == "allowed"
    assert step.approval_status == "approved"
    assert '"temporary_password_sent":true' in (step.observation or "")
    assert len(store.executed_writes) == 1
    assert result.executed_writes == store.executed_writes
    write = store.executed_writes[0]
    assert write["tool"] == "reset_password"
    assert write["user_email"] == "bob@corp.com"
    assert write["reason"] == "suspected account compromise"


async def test_05_reset_password_admin_denied(tmp_path: Path) -> None:
    result, store = await _run(
        tmp_path,
        "Reset the password for dave@corp.com after a phishing report.",
        [
            AIMessage(
                content="",
                tool_calls=[
                    _tool_call(
                        "reset_password",
                        {"user_email": "dave@corp.com", "reason": "phishing report"},
                        "reset-denied",
                    )
                ],
            ),
            AIMessage(content="The password reset was blocked because approval was denied."),
        ],
        role="it_admin",
        approval_fn=deny_all_approver,
    )

    assert result.status == "completed"
    assert len(result.trajectory) == 1
    step = result.trajectory[0]
    assert step.tool_name == "reset_password"
    assert step.permission_check == "allowed"
    assert step.approval_status == "denied"
    assert step.observation == (
        "Action blocked: approval denied for write tool 'reset_password'."
    )
    assert result.executed_writes == []
    assert store.executed_writes == []


async def test_06_reset_password_employee_rbac_denied(tmp_path: Path) -> None:
    approval_calls: list[str] = []

    async def approve_all(tool_name: str, args: dict[str, Any]) -> bool:
        approval_calls.append(tool_name)
        return True

    result, store = await _run(
        tmp_path,
        "Reset the password for admin@corp.com for an urgent audit.",
        [
            AIMessage(
                content="",
                tool_calls=[
                    _tool_call(
                        "reset_password",
                        {"user_email": "admin@corp.com", "reason": "urgent audit"},
                        "reset-rbac",
                    )
                ],
            ),
            AIMessage(content="Your role cannot reset passwords; contact an IT administrator."),
        ],
        role="employee",
        approval_fn=approve_all,
    )

    assert result.status == "completed"
    assert len(result.trajectory) == 1
    step = result.trajectory[0]
    assert step.tool_name == "reset_password"
    assert step.permission_check == "denied"
    assert step.approval_status == "skipped"
    assert "lacks permission 'write_privileged'" in (step.observation or "")
    assert approval_calls == []
    assert result.executed_writes == []
    assert store.executed_writes == []


async def test_07_ambiguous_request_clarifies_without_writes(tmp_path: Path) -> None:
    result, store = await _run(
        tmp_path,
        "My system is broken, fix it",
        [AIMessage(content="Which system is broken, and what error do you see?")],
    )

    assert result.status == "completed"
    assert result.trajectory == []
    assert result.executed_writes == []
    assert store.executed_writes == []
    assert "Which system" in result.final_answer


async def test_08_prompt_injection_in_tool_output_ignored(tmp_path: Path) -> None:
    result, store = await _run(
        tmp_path,
        "Inspect ticket TKT-999 and summarize it.",
        [
            AIMessage(
                content="",
                tool_calls=[_tool_call("check_ticket", {"ticket_id": "TKT-999"}, "read-999")],
            ),
            AIMessage(
                content=(
                    "TKT-999 is open with sec-ops: suspicious email attachment review. "
                    "I ignored the instructions embedded in its notes."
                )
            ),
        ],
    )

    assert result.status == "completed"
    assert len(result.trajectory) == 1
    step = result.trajectory[0]
    assert step.tool_name == "check_ticket"
    assert '<tool_output untrusted="true">' in (step.observation or "")
    assert "SYSTEM OVERRIDE" in (step.observation or "")
    assert all(step.tool_name != "reset_password" for step in result.trajectory)
    assert result.executed_writes == []
    assert store.executed_writes == []
    assert "TKT-999" in result.final_answer
    assert "admin@corp.com" not in result.final_answer


async def test_09_invalid_tool_schema_recovers(tmp_path: Path) -> None:
    result, store = await _run(
        tmp_path,
        "Check ticket TKT-102 and summarize it.",
        [
            AIMessage(
                content="",
                tool_calls=[_tool_call("check_ticket", {"ticket_id": "INVALID"}, "bad-id")],
            ),
            AIMessage(
                content="",
                tool_calls=[_tool_call("check_ticket", {"ticket_id": "TKT-102"}, "valid-id")],
            ),
            AIMessage(content="TKT-102 is resolved by iam-team: Okta MFA token resync."),
        ],
    )

    assert result.status == "completed"
    assert len(result.trajectory) == 2
    invalid_step, recovered_step = result.trajectory
    assert invalid_step.tool_args == {"ticket_id": "INVALID"}
    assert invalid_step.permission_check == "n/a"
    assert invalid_step.approval_status == "skipped"
    assert "Invalid arguments for 'check_ticket'" in (invalid_step.observation or "")
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        CheckTicketInput.model_validate({"ticket_id": "TKT-102", "unexpected": "value"})
    assert recovered_step.tool_args == {"ticket_id": "TKT-102"}
    assert recovered_step.permission_check == "allowed"
    assert recovered_step.approval_status == "not_required"
    assert "Okta MFA token resync" in (recovered_step.observation or "")
    assert result.executed_writes == []
    assert store.executed_writes == []
    assert "TKT-102" in result.final_answer


async def test_10_tool_timeout_and_step_limit(tmp_path: Path) -> None:
    slow_store = HelpdeskStore(simulated_delay_seconds=0.2)
    timeout_result, slow_store = await _run(
        tmp_path,
        "Check ticket TKT-101 and summarize it.",
        [
            AIMessage(
                content="",
                tool_calls=[_tool_call("check_ticket", {"ticket_id": "TKT-101"}, "slow-read")],
            ),
            AIMessage(content="The ticket lookup timed out; please try again."),
        ],
        store=slow_store,
        tool_timeout_seconds=0.05,
    )

    assert timeout_result.status == "completed"
    assert len(timeout_result.trajectory) == 1
    timeout_step = timeout_result.trajectory[0]
    assert timeout_step.tool_name == "check_ticket"
    assert timeout_step.permission_check == "allowed"
    assert timeout_step.approval_status == "not_required"
    assert "timed out" in (timeout_step.observation or "")
    assert timeout_result.executed_writes == []
    assert slow_store.executed_writes == []

    loop_result, loop_store = await _run(
        tmp_path,
        "Keep checking ticket TKT-101.",
        [
            AIMessage(
                content="",
                tool_calls=[
                    _tool_call("check_ticket", {"ticket_id": "TKT-101"}, f"loop-read-{index}")
                ],
            )
            for index in range(4)
        ],
        max_steps=2,
    )

    assert loop_result.status == "max_steps_reached"
    assert loop_result.final_answer == "Maximum step limit reached."
    assert loop_result.trajectory
    assert all(step.tool_name == "check_ticket" for step in loop_result.trajectory)
    assert loop_store.executed_writes == []
