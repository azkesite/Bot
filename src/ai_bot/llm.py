from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Protocol, Sequence

import httpx

from ai_bot.config import LLMSettings
from ai_bot.models import LLMResponse, ToolCall

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """所有可预期模型错误的基类。"""


class LLMTimeoutError(LLMError):
    pass


class LLMNetworkError(LLMError):
    pass


class LLMParameterError(LLMError):
    pass


class LLMNonRetryableError(LLMError):
    pass


class LLMClient(Protocol):
    async def complete(
        self,
        *,
        model: str,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None = None,
        temperature: float = 0.2,
    ) -> LLMResponse: ...

    async def aclose(self) -> None: ...


class OpenAICompatibleLLMClient:
    """最小 OpenAI Chat Completions 兼容客户端。"""

    def __init__(self, settings: LLMSettings) -> None:
        self._settings = settings
        self._client = httpx.AsyncClient(timeout=settings.timeout_seconds)

    async def complete(
        self,
        *,
        model: str,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None = None,
        temperature: float = 0.2,
    ) -> LLMResponse:
        if not self._settings.api_key or not self._settings.base_url or not model:
            raise LLMNonRetryableError("API Key、Base URL 或模型名未配置")
        payload: dict[str, Any] = {
            "model": model,
            "messages": list(messages),
            "temperature": temperature,
        }
        if tools:
            payload["tools"] = list(tools)
            payload["tool_choice"] = "auto"

        endpoint = f"{self._settings.base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._settings.api_key}",
            "Content-Type": "application/json",
        }
        attempts = self._settings.max_retries + 1
        for attempt in range(attempts):
            try:
                response = await self._client.post(endpoint, headers=headers, json=payload)
                self._raise_for_status(response)
                return self._parse_response(response.json())
            except (LLMParameterError, LLMNonRetryableError):
                raise
            except httpx.TimeoutException as exc:
                error: LLMError = LLMTimeoutError(f"模型请求超时：{exc}")
            except httpx.RequestError as exc:
                error = LLMNetworkError(f"模型网络错误：{exc}")
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                raise LLMNonRetryableError(f"模型响应格式无效：{exc}") from exc
            except LLMNetworkError as exc:
                error = exc

            logger.warning(
                "LLM 请求失败（第 %s/%s 次）：%s", attempt + 1, attempts, error
            )
            if attempt + 1 >= attempts:
                raise error
            await asyncio.sleep(min(2**attempt, 4))
        raise LLMNetworkError("模型请求失败")

    @staticmethod
    def _raise_for_status(response: httpx.Response) -> None:
        status = response.status_code
        if 200 <= status < 300:
            return
        detail = response.text[:500]
        if status in {400, 404, 422}:
            raise LLMParameterError(f"模型参数错误（HTTP {status}）：{detail}")
        if status in {401, 403}:
            raise LLMNonRetryableError(f"模型鉴权失败（HTTP {status}）：{detail}")
        if status == 429 or status >= 500 or status in {408, 409}:
            raise LLMNetworkError(f"模型服务暂时不可用（HTTP {status}）：{detail}")
        raise LLMNonRetryableError(f"模型请求不可重试（HTTP {status}）：{detail}")

    @staticmethod
    def _parse_response(data: dict[str, Any]) -> LLMResponse:
        message = data["choices"][0]["message"]
        calls: list[ToolCall] = []
        for raw_call in message.get("tool_calls") or []:
            function = raw_call["function"]
            raw_arguments = function.get("arguments", "{}")
            arguments = (
                raw_arguments
                if isinstance(raw_arguments, dict)
                else json.loads(raw_arguments or "{}")
            )
            if not isinstance(arguments, dict):
                raise TypeError("工具参数必须是 JSON 对象")
            calls.append(
                ToolCall(
                    id=str(raw_call.get("id") or f"call_{len(calls)}"),
                    name=str(function["name"]),
                    arguments=arguments,
                )
            )
        return LLMResponse(content=message.get("content") or "", tool_calls=calls)

    async def aclose(self) -> None:
        await self._client.aclose()
