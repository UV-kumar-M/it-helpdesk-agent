# IT Helpdesk Agent

Guarded Python 3.12 IT helpdesk agent with typed configuration, a retrying async HTTP client, and an offline test suite.

## Setup

```powershell
uv sync
copy .env.example .env
```

Set `LLM_API_KEY` in `.env`. Configuration is loaded through `Settings` using the `LLM_` environment prefix.

## Architecture

- `src/helpdesk_agent/config.py` — `pydantic-settings` configuration with API/retry limits and agent guardrail limits (`max_steps`, `tool_timeout_seconds`, `trajectory_log_path`).
- `src/helpdesk_agent/models.py` — Pydantic schemas for typed LLM requests and responses.
- `src/helpdesk_agent/client.py` — `AsyncLLMClient` with timeout-bounded, retrying `complete_json` and `notify_webhook` helpers.
- `src/helpdesk_agent/` — package root reserved for the tools, guardrails, LangGraph agent, and demo runner added in later milestones.

Tool observations are treated as untrusted data, and write actions are gated by RBAC plus explicit approval.

## Commands

```powershell
uv run python -m pytest -v
uv run python -m helpdesk_agent.demo --mock
```
