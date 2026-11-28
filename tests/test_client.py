import json

import httpx
import pytest
from pydantic import SecretStr

from helpdesk_agent.client import AsyncLLMClient, LLMClientError
from helpdesk_agent.config import Settings
from helpdesk_agent.models import LLMRequest


def make_settings(max_retries: int = 2) -> Settings:
    return Settings(
        _env_file=None,
        api_key=SecretStr("test-key"),
        timeout_seconds=2.0,
        max_retries=max_retries,
        retry_delay=0.0,
    )

def make_body(data: dict[str, object]) -> dict[str, object]:
    return {"choices": [{"message": {"content": json.dumps(data)}}]}


async def test_client_success() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = make_body({"category": "Auth", "priority": 4, "summary": "Login failed"})
        return httpx.Response(200, json=body)

    client = AsyncLLMClient(make_settings(), transport=httpx.MockTransport(handler))
    res = await client.complete_json(LLMRequest(prompt="User cannot log in"))
    assert res.category == "Auth"
    assert res.priority == 4


async def test_client_retries_on_503_then_succeeds() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(503, json={"error": "unavailable"})
        body = make_body({"category": "Billing", "priority": 2, "summary": "Invoice issue"})
        return httpx.Response(200, json=body)

    client = AsyncLLMClient(make_settings(max_retries=2), transport=httpx.MockTransport(handler))
    res = await client.complete_json(LLMRequest(prompt="Invoice duplicate"))
    assert calls == 2
    assert res.category == "Billing"


async def test_client_exhausts_retries_on_503() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503, json={"error": "down"})

    client = AsyncLLMClient(make_settings(max_retries=2), transport=httpx.MockTransport(handler))
    with pytest.raises(LLMClientError, match="3 attempt"):
        await client.complete_json(LLMRequest(prompt="Server down"))
    assert calls == 3


async def test_client_handles_timeout_with_retries() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("timed out")

    client = AsyncLLMClient(make_settings(max_retries=1), transport=httpx.MockTransport(handler))
    with pytest.raises(LLMClientError, match="2 attempt"):
        await client.complete_json(LLMRequest(prompt="Slow endpoint"))
    assert calls == 2


async def test_client_rejects_invalid_schema() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = make_body({"category": "DB", "priority": 99, "summary": "Bad"})
        return httpx.Response(200, json=body)

    client = AsyncLLMClient(make_settings(), transport=httpx.MockTransport(handler))
    with pytest.raises(LLMClientError, match="Invalid response payload"):
        await client.complete_json(LLMRequest(prompt="Bad priority"))