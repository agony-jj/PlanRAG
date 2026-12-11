"""Synchronous text chat foundation; isolated sessions, explicit thinking mode.

No credentials, message bodies or reasoning are written to disk by this module.
SDK retries are disabled; this adapter is the single owner of network retries.
"""

import time
from collections.abc import Sequence
from typing import Literal
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI
from pydantic import ConfigDict, Field

from planrag.config import Settings
from planrag.schemas.parsing import Schema


class ChatMessage(Schema):
    model_config = ConfigDict(extra="forbid", frozen=True)
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class ChatUsage(Schema):
    # Missing statistics remain null, never silently converted to zero usage.
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    prompt_cache_hit_tokens: int | None = Field(default=None, ge=0)
    prompt_cache_miss_tokens: int | None = Field(default=None, ge=0)
    reasoning_tokens: int | None = Field(default=None, ge=0)


class ChatCall(Schema):
    call_id: str
    requested_model: str
    response_model: str | None = None
    response_id: str | None = None
    thinking: Literal["enabled"] = "enabled"
    reasoning_effort: Literal["low", "high", "max"]
    status: Literal["success", "failed"] = "failed"
    attempts: int = 0
    elapsed_seconds: float = 0
    finish_reason: str | None = None
    usage: ChatUsage = Field(default_factory=ChatUsage)
    error_code: str | None = None


class ChatResult(Schema):
    content: str
    # Available in memory separately; omitted from default serialization/repr.
    reasoning_content: str | None = Field(default=None, exclude=True, repr=False)
    call: ChatCall


class ChatError(RuntimeError):
    """Sanitized error; raw SDK exceptions/headers/bodies are never exposed."""

    def __init__(self, code: str, *, retryable: bool = False, attempts: int = 0):
        self.code, self.retryable, self.attempts = code, retryable, attempts
        super().__init__(f"DeepSeek chat failed: {code} (attempts={attempts})")


class DeepSeekChatClient:
    def __init__(self, settings: Settings | None = None, *, transport=None, sleep=time.sleep):
        self.settings = settings or Settings()
        self.transport, self.sleep = transport, sleep
        self.calls: list[ChatCall] = []

    def complete(self, messages: Sequence[ChatMessage | dict], *, json_mode: bool = False) -> ChatResult:
        validated = [ChatMessage.model_validate(m) for m in messages]
        if not validated or validated[-1].role != "user" or any(not m.content.strip() for m in validated):
            raise ValueError("Chat requires nonempty messages ending in a user message")
        parts = urlsplit(self.settings.deepseek_base_url)
        if (parts.scheme != "https" or not parts.hostname or parts.username or parts.password
                or parts.query or parts.fragment):
            raise ValueError("DeepSeek base URL must be HTTPS without credentials/query/fragment")
        # Read only when a real request is about to be made, never during construction.
        secret = self.settings.require_api_key("deepseek")
        call = ChatCall(call_id=str(uuid4()), requested_model=self.settings.deepseek_model,
                        reasoning_effort=self.settings.deepseek_reasoning_effort)
        started = time.monotonic()
        try:
            with httpx.Client(transport=self.transport, follow_redirects=False) as http:
                with OpenAI(api_key=secret.get_secret_value(), base_url=self.settings.deepseek_base_url,
                            http_client=http, max_retries=0,
                            timeout=self.settings.deepseek_timeout_seconds) as sdk:
                    kwargs = dict(
                        model=self.settings.deepseek_model,
                        messages=[m.model_dump() for m in validated],
                        reasoning_effort=self.settings.deepseek_reasoning_effort,
                        extra_body={"thinking": {"type": "enabled"}},
                        max_tokens=self.settings.deepseek_max_tokens,
                        stream=False,
                    )
                    if json_mode:
                        # Business prompt must also explicitly instruct JSON output.
                        kwargs["response_format"] = {"type": "json_object"}
                    for attempt in range(self.settings.deepseek_max_retries + 1):
                        call.attempts = attempt + 1
                        try:
                            response = sdk.chat.completions.create(**kwargs)
                            break
                        except (APITimeoutError, APIConnectionError, APIStatusError) as exc:
                            if isinstance(exc, APITimeoutError):
                                code, retryable = "timeout", True
                            elif isinstance(exc, APIConnectionError):
                                code, retryable = "connection", True
                            else:
                                status = exc.status_code
                                code = {401: "authentication", 402: "insufficient_balance", 403: "permission",
                                        429: "rate_limit"}.get(status, f"http_{status}")
                                retryable = status in (408, 429) or status >= 500
                            if not retryable or attempt == self.settings.deepseek_max_retries:
                                raise ChatError(code, retryable=retryable, attempts=call.attempts) from None
                            self.sleep(min(2 ** attempt, 8))
            call.response_id, call.response_model = response.id, response.model
            if response.usage is not None:
                raw = response.usage.model_dump()
                usage = {key: raw.get(key) for key in ChatUsage.model_fields}
                usage["reasoning_tokens"] = (raw.get("completion_tokens_details") or {}).get("reasoning_tokens")
                call.usage = ChatUsage.model_validate(usage)
            if len(response.choices) != 1:
                raise ChatError("invalid_choices", attempts=call.attempts)
            choice = response.choices[0]
            call.finish_reason = choice.finish_reason
            if choice.finish_reason != "stop":
                raise ChatError("truncated" if choice.finish_reason == "length" else "incomplete_response",
                                attempts=call.attempts)
            message = choice.message
            if message.tool_calls or message.refusal:
                raise ChatError("unexpected_response", attempts=call.attempts)
            if not isinstance(message.content, str) or not message.content.strip():
                raise ChatError("empty_content", attempts=call.attempts)
            reasoning = getattr(message, "reasoning_content", None)
            if reasoning is not None and not isinstance(reasoning, str):
                raise ChatError("invalid_reasoning", attempts=call.attempts)
            call.status = "success"
            return ChatResult(content=message.content, reasoning_content=reasoning, call=call)
        except ChatError as exc:
            call.error_code = exc.code
            raise
        except Exception:
            call.error_code = "invalid_response"
            raise ChatError("invalid_response", attempts=call.attempts) from None
        finally:
            call.elapsed_seconds = round(time.monotonic() - started, 4)
            self.calls.append(call)

    def new_session(self, system_prompt: str | None = None) -> "ChatSession":
        return ChatSession(self, system_prompt)


class ChatSession:
    """Memory-only history, one instance per unit; commit only successful turns.

    Use sequentially; one session is not intended for concurrent callers.
    """

    def __init__(self, client: DeepSeekChatClient, system_prompt: str | None = None):
        self.client = client
        self.session_id = str(uuid4())
        self._system = ChatMessage(role="system", content=system_prompt) if system_prompt is not None else None
        self._messages: list[ChatMessage] = [self._system] if self._system else []

    @property
    def messages(self) -> tuple[ChatMessage, ...]:
        return tuple(self._messages)

    def send(self, content: str, *, json_mode: bool = False) -> ChatResult:
        user = ChatMessage(role="user", content=content)
        result = self.client.complete([*self._messages, user], json_mode=json_mode)
        # This text-only chat API does not send reasoning_content back to the model.
        self._messages.extend([user, ChatMessage(role="assistant", content=result.content)])
        return result

    def clear(self):
        self._messages = [self._system] if self._system else []
