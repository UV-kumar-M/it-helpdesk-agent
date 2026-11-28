from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal

Role = Literal["employee", "it_admin"]

ROLE_PERMISSIONS: dict[Role, set[str]] = {
    "employee": {"read", "write_basic"},
    "it_admin": {"read", "write_basic", "write_privileged"},
}

ApprovalFn = Callable[[str, dict[str, Any]], Awaitable[bool]]


def check_permission(role: Role, required_permission: str) -> tuple[bool, str]:
    if required_permission in ROLE_PERMISSIONS.get(role, set()):
        return True, f"Role '{role}' is permitted to perform '{required_permission}'."
    return False, f"Access denied: role '{role}' lacks permission '{required_permission}'."


async def deny_all_approver(tool_name: str, args: dict[str, Any]) -> bool:
    """Fail-safe default: never approve a write action."""
    return False


@dataclass(frozen=True)
class GateDecision:
    allowed: bool
    permission_check: Literal["allowed", "denied", "n/a"]
    approval_status: Literal["not_required", "approved", "denied", "skipped"]
    observation: str | None = None


async def evaluate_tool_gate(
    role: Role,
    tool_name: str,
    required_permission: str,
    validated_args: dict[str, Any],
    approval_fn: ApprovalFn = deny_all_approver,
) -> GateDecision:
    permitted, reason = check_permission(role, required_permission)
    if not permitted:
        return GateDecision(
            allowed=False,
            permission_check="denied",
            approval_status="skipped",
            observation=reason,
        )

    if required_permission == "read":
        return GateDecision(
            allowed=True,
            permission_check="allowed",
            approval_status="not_required",
        )

    if not await approval_fn(tool_name, validated_args):
        return GateDecision(
            allowed=False,
            permission_check="allowed",
            approval_status="denied",
            observation=f"Action blocked: approval denied for write tool '{tool_name}'.",
        )

    return GateDecision(
        allowed=True,
        permission_check="allowed",
        approval_status="approved",
    )


def wrap_tool_output(raw_json: str) -> str:
    return f'<tool_output untrusted="true">\n{raw_json}\n</tool_output>'
