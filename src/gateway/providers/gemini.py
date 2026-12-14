"""Async Google Gemini provider using the official google-genai SDK."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from typing import Any

from google import genai
from google.genai import types

from gateway.providers.base import (
    LLMProvider,
    ProviderError,
    ProviderResult,
    ProviderUnavailableError,
    StreamDelta,
)
from gateway.schemas import ChatCompletionRequest, FunctionCallPayload, ToolCall


class GeminiProvider(LLMProvider):
    name = "gemini"

    def __init__(self, api_key: str) -> None:
        self._api_key = api_key
        self._client = genai.Client(api_key=api_key) if api_key else None

    def _require_client(self) -> genai.Client:
        if self._client is None:
            raise ProviderUnavailableError(
                "GEMINI_API_KEY is not configured. Set it in .env to call Google Gemini."
            )
        return self._client

    @staticmethod
    def _build_payload(
        request: ChatCompletionRequest,
    ) -> tuple[list[types.Content], types.GenerateContentConfig]:
        system_parts: list[str] = []
        contents: list[types.Content] = []

        for msg in request.messages:
            if msg.role == "system":
                if msg.content:
                    system_parts.append(msg.content)
                continue

            role = "model" if msg.role == "assistant" else "user"
            parts: list[types.Part] = []

            if msg.role == "tool":
                try:
                    parsed: Any = json.loads(msg.content or "{}")
                    if not isinstance(parsed, dict):
                        parsed = {"result": parsed}
                except json.JSONDecodeError:
                    parsed = {"result": msg.content or ""}
                parts.append(
                    types.Part.from_function_response(
                        name=msg.name or "tool",
                        response=parsed,
                    )
                )
            else:
                if msg.content:
                    parts.append(types.Part.from_text(text=msg.content))
                if msg.tool_calls:
                    for tc in msg.tool_calls:
                        try:
                            args = json.loads(tc.function.arguments or "{}")
                        except json.JSONDecodeError:
                            args = {}
                        parts.append(
                            types.Part.from_function_call(
                                name=tc.function.name,
                                args=args,
                            )
                        )

            if parts:
                contents.append(types.Content(role=role, parts=parts))

        gemini_tools: list[types.Tool] | None = None
        if request.tools:
            declarations = [
                types.FunctionDeclaration(
                    name=tool.function.name,
                    description=tool.function.description or "",
                    parameters_json_schema=tool.function.parameters or {"type": "object"},
                )
                for tool in request.tools
            ]
            gemini_tools = [types.Tool(function_declarations=declarations)]

        config = types.GenerateContentConfig(
            system_instruction="\n\n".join(system_parts) if system_parts else None,
            temperature=request.temperature,
            max_output_tokens=request.max_tokens,
            tools=gemini_tools,
        )
        return contents, config

    @staticmethod
    def _extract_tool_calls(response: Any) -> list[ToolCall]:
        tool_calls: list[ToolCall] = []
        function_calls = getattr(response, "function_calls", None) or []
        for fc in function_calls:
            args = getattr(fc, "args", None) or {}
            tool_calls.append(
                ToolCall(
                    function=FunctionCallPayload(
                        name=getattr(fc, "name", "unknown"),
                        arguments=json.dumps(args),
                    )
                )
            )
        return tool_calls

    @staticmethod
    def _extract_usage(response: Any) -> tuple[int, int]:
        meta = getattr(response, "usage_metadata", None)
        if not meta:
            return 0, 0
        prompt_tokens = int(getattr(meta, "prompt_token_count", 0) or 0)
        completion_tokens = int(getattr(meta, "candidates_token_count", 0) or 0)
        return prompt_tokens, completion_tokens

    async def complete(self, request: ChatCompletionRequest, model: str) -> ProviderResult:
        client = self._require_client()
        contents, config = self._build_payload(request)

        start = time.perf_counter()
        try:
            response = await client.aio.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
        except Exception as exc:  # noqa: BLE001
            raise ProviderError(f"Gemini completion failed: {exc}") from exc

        total_ms = (time.perf_counter() - start) * 1000.0
        prompt_tokens, completion_tokens = self._extract_usage(response)
        tool_calls = self._extract_tool_calls(response)
        raw_text = getattr(response, "text", None)
        text = raw_text if not tool_calls else (raw_text or None)
        finish_reason = "tool_calls" if tool_calls else "stop"
        tpot_ms = (total_ms / completion_tokens) if completion_tokens > 0 else 0.0

        return ProviderResult(
            model=model,
            content=text,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            ttft_ms=round(total_ms, 2),
            tpot_ms=round(tpot_ms, 2),
            total_latency_ms=round(total_ms, 2),
        )

    async def stream(
        self, request: ChatCompletionRequest, model: str
    ) -> AsyncIterator[StreamDelta]:
        client = self._require_client()
        contents, config = self._build_payload(request)

        prompt_tokens = 0
        completion_tokens = 0
        finish_reason = "stop"

        try:
            stream_resp = await client.aio.models.generate_content_stream(
                model=model,
                contents=contents,
                config=config,
            )
            async for chunk in stream_resp:
                p_tok, c_tok = self._extract_usage(chunk)
                if p_tok:
                    prompt_tokens = p_tok
                if c_tok:
                    completion_tokens = c_tok

                tool_calls = self._extract_tool_calls(chunk)
                text = getattr(chunk, "text", None)
                if tool_calls:
                    finish_reason = "tool_calls"
                    yield StreamDelta(tool_calls=tool_calls)
                elif text:
                    yield StreamDelta(content=text)
        except Exception as exc:  # noqa: BLE001
            raise ProviderError(f"Gemini stream failed: {exc}") from exc

        yield StreamDelta(
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            is_final=True,
        )
