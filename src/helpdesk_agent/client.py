import asyncio
import json
from typing import Any

import httpx
from pydantic import ValidationError

from helpdesk_agent.config import Settings
from helpdesk_agent.models import LLMRequest, LLMResponse

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class LLMClientError(Exception):
    """Raised when the LLM request fails after retries or returns invalid data."""


class AsyncLLMClient:
    def __init__(
        self,
        settings: Settings,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.settings = settings
        self._transport = transport

    async def complete_json(self, request: LLMRequest) -> LLMResponse:
        headers = {
            "Authorization": f"Bearer {self.settings.api_key.get_secret_value()}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.settings.model,
            "temperature": request.temperature,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": request.prompt}],
        }

        last_error: Exception | None = None
        attempts = self.settings.max_retries + 1

        async with httpx.AsyncClient(
            base_url=self.settings.base_url,
            timeout=self.settings.timeout_seconds,
            transport=self._transport,
        ) as client:
            for attempt in range(attempts):
                try:
                    resp = await client.post("/chat/completions", headers=headers, json=payload)
                    if resp.status_code in RETRYABLE_STATUS_CODES:
                        raise httpx.HTTPStatusError(
                            f"Retryable status {resp.status_code}",
                            request=resp.request,
                            response=resp,
                        )
                    resp.raise_for_status()
                    content = resp.json()["choices"][0]["message"]["content"]
                    return LLMResponse.model_validate(json.loads(content))
                except (httpx.TimeoutException, httpx.HTTPStatusError) as exc:
                    last_error = exc
                    is_retryable = isinstance(exc, httpx.TimeoutException) or (
                        exc.response.status_code in RETRYABLE_STATUS_CODES
                    )
                    if is_retryable and attempt < attempts - 1:
                        await asyncio.sleep(self.settings.retry_delay)
                        continue
                    break
                except (
                    KeyError, IndexError, TypeError, json.JSONDecodeError, ValidationError
                ) as exc:
                    raise LLMClientError(f"Invalid response payload: {exc}") from exc

        msg = f"Request failed after {attempts} attempt(s): {last_error}"
        raise LLMClientError(msg) from last_error

    async def notify_webhook(self, event: dict[str, Any]) -> bool:
        headers = {
            "Authorization": f"Bearer {self.settings.api_key.get_secret_value()}",
            "Content-Type": "application/json",
        }
        attempts = self.settings.max_retries + 1

        async with httpx.AsyncClient(
            base_url=self.settings.base_url,
            timeout=self.settings.timeout_seconds,
            transport=self._transport,
        ) as client:
            for attempt in range(attempts):
                try:
                    resp = await client.post("/webhook", headers=headers, json=event)
                    if resp.status_code in RETRYABLE_STATUS_CODES:
                        raise httpx.HTTPStatusError(
                            f"Retryable status {resp.status_code}",
                            request=resp.request,
                            response=resp,
                        )
                    resp.raise_for_status()
                    return True
                except (httpx.TimeoutException, httpx.HTTPStatusError) as exc:
                    is_retryable = isinstance(exc, httpx.TimeoutException) or (
                        exc.response.status_code in RETRYABLE_STATUS_CODES
                    )
                    if is_retryable and attempt < attempts - 1:
                        await asyncio.sleep(self.settings.retry_delay)
                        continue
                    return False

        return False
