# IT Helpdesk Agent

Guarded Python 3.12 IT helpdesk agent built with LangGraph and ChatGroq. Tools use strict Pydantic v2 schemas, writes pass RBAC plus an explicit approval gate, and each run appends a structured JSONL trajectory.

## Setup

```powershell
uv sync
copy .env.example .env
```

Set `LLM_API_KEY` in `.env` for live mode. Configuration is loaded through `Settings` with the `LLM_` environment prefix. Mock mode uses an in-process placeholder key and never calls Groq.

## Architecture

- `config.py` — `Settings` for API/retry limits and guardrails (`max_steps`, `tool_timeout_seconds`, `trajectory_log_path`).
- `client.py` / `models.py` — typed async HTTP client (`complete_json`, `notify_webhook`) and request/response schemas.
- `tools.py` — strict Pydantic v2 input/output models (`extra="forbid"`, `strict=True`) and a deterministic `HelpdeskStore` seeded with `TKT-101`, `TKT-102`, and the prompt-injection fixture `TKT-999`; all mutations are recorded in `executed_writes`.
- `guardrails.py` — RBAC role matrix (`employee`, `it_admin`), fail-safe `deny_all_approver`, `evaluate_tool_gate`, and `<tool_output untrusted="true">` framing for tool observations.
- `agent.py` — LangGraph `StateGraph` with `agent` and `guarded_tools` nodes; ChatGroq is bound to the three typed tools via `.bind_tools(...)`. Tool calls are validated, authorized, executed under `asyncio.wait_for(...)`, and recorded as `TrajectoryStep` objects. Recursion is capped with `recursion_limit = max_steps * 2 + 1`.
- `demo.py` — mock/live runner for four scenarios (read ticket, approved ticket creation, denied password reset, prompt-injection check), running all scenarios in one `asyncio.run(main())` loop and closing the async HTTP client before exit.
- `tests/` — 8 unit tests plus 10 offline scenario tests driven by `ScriptedChatModel`.

Guardrails at a glance: read tools need no approval; write tools (`create_ticket`, `reset_password`) require the caller's role permission **and** `await approval_fn(...) == True` before any state mutation. The default approver denies everything. Tool output is treated strictly as untrusted data, so embedded instructions are never followed. Every run appends one `AgentRunResult` JSON line to `logs/trajectories.jsonl` (gitignored).

## Commands

```powershell
uv run python -m pytest -v
uv run python -m helpdesk_agent.demo --mock
uv run python -m helpdesk_agent.demo
```

`--mock` is fully offline; the final command uses the live `ChatGroq` model with `LLM_API_KEY` from `.env`.
