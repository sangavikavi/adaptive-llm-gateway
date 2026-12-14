"""Async OpenAI-compatible vLLM provider for self-hosted specialist models."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from gateway.providers.base import (
    LLMProvider,
    ProviderError,
    ProviderResult,
    ProviderUnavailableError,
    StreamDelta,
)
from gateway.schemas import ChatCompletionRequest, FunctionCallPayload, ToolCall


class VLLMProvider(LLMProvider):
    name = "vllm"

    def __init__(
        self,
        base_url: str,
        api_key: str = "EMPTY",
        timeout_seconds: float = 30.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        self._client = httpx.AsyncClient(timeout=timeout_seconds)

    async def close(self) -> None:
        await self._client.aclose()

    @staticmethod
    def _build_body(request: ChatCompletionRequest, model: str, stream: bool) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model,
            "messages": [m.model_dump(exclude_none=True) for m in request.messages],
            "temperature": request.temperature,
            "stream": stream,
        }
        if request.max_tokens is not None:
            body["max_tokens"] = request.max_tokens
        if request.tools:
            body["tools"] = [t.model_dump(exclude_none=True) for t in request.tools]
        if stream:
            body["stream_options"] = {"include_usage": True}
        return body

    @staticmethod
    def _parse_tool_calls(raw_calls: list[dict[str, Any]] | None) -> list[ToolCall]:
        if not raw_calls:
            return []
        parsed: list[ToolCall] = []
        for tc in raw_calls:
            fn = tc.get("function", {})
            args = fn.get("arguments", "{}")
            if not isinstance(args, str):
                args = json.dumps(args)
            parsed.append(
                ToolCall(
                    id=tc.get("id") or f"call_{len(parsed)}",
                    function=FunctionCallPayload(name=fn.get("name", "unknown"), arguments=args),
                )
            )
        return parsed

    async def complete(self, request: ChatCompletionRequest, model: str) -> ProviderResult:
        url = f"{self._base_url}/chat/completions"
        payload = self._build_body(request, model=model, stream=False)

        start = time.perf_counter()
        try:
            resp = await self._client.post(url, headers=self._headers, json=payload)
            resp.raise_for_status()
        except (httpx.ConnectError, httpx.TimeoutException) as exc:
            raise ProviderUnavailableError(f"vLLM unreachable at {url}: {exc}") from exc
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code >= 500:
                raise ProviderUnavailableError(
                    f"vLLM server error ({exc.response.status_code}): {exc.response.text}"
                ) from exc
            raise ProviderError(
                f"vLLM request error ({exc.response.status_code}): {exc.response.text}"
            ) from exc

        total_ms = (time.perf_counter() - start) * 1000.0
        data = resp.json()
        choice = data["choices"][0]
        msg = choice.get("message", {})
        usage = data.get("usage", {})
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        completion_tokens = int(usage.get("completion_tokens", 0))
        tpot_ms = (total_ms / completion_tokens) if completion_tokens > 0 else 0.0

        return ProviderResult(
            model=data.get("model", model),
            content=msg.get("content"),
            tool_calls=self._parse_tool_calls(msg.get("tool_calls")),
            finish_reason=choice.get("finish_reason") or "stop",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            ttft_ms=round(total_ms, 2),
            tpot_ms=round(tpot_ms, 2),
            total_latency_ms=round(total_ms, 2),
        )

    async def stream(
        self, request: ChatCompletionRequest, model: str
    ) -> AsyncIterator[StreamDelta]:
        url = f"{self._base_url}/chat/completions"
        payload = self._build_body(request, model=model, stream=True)

        prompt_tokens = 0
        completion_tokens = 0
        finish_reason = "stop"

        try:
            async with self._client.stream(
                "POST", url, headers=self._headers, json=payload
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    raw = line[len("data:") :].strip()
                    if raw == "[DONE]":
                        break
                    chunk = json.loads(raw)
                    usage = chunk.get("usage")
                    if usage:
                        prompt_tokens = int(usage.get("prompt_tokens", prompt_tokens))
                        completion_tokens = int(usage.get("completion_tokens", completion_tokens))
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta", {})
                    if choices[0].get("finish_reason"):
                        finish_reason = choices[0]["finish_reason"]
                    if delta.get("content"):
                        yield StreamDelta(content=delta["content"])
                    if delta.get("tool_calls"):
                        yield StreamDelta(tool_calls=self._parse_tool_calls(delta["tool_calls"]))
        except (httpx.ConnectError, httpx.TimeoutException) as exc:
            raise ProviderUnavailableError(f"vLLM stream unreachable at {url}: {exc}") from exc
        except httpx.HTTPStatusError as exc:
            raise ProviderUnavailableError(f"vLLM stream error: {exc}") from exc

        yield StreamDelta(
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            is_final=True,
        )
