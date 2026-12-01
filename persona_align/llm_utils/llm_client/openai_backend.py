#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
OpenAI API backend.
"""

import asyncio
import logging
import os
import time
from collections.abc import Generator
from typing import Type

import openai
from pydantic import BaseModel

from persona_align.llm_utils.llm_client.base import LLMBackend

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)

_MAX_RETRIES = 6
_INITIAL_BACKOFF = 60.0


class OpenAIBackend(LLMBackend):
    """OpenAI API backend."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gpt-4",
        organization: str | None = None,
        system_role: str = "developer",
        show_progress: bool = False,
        base_url: str | None = None,
        default_max_tokens: int | None = None,
        extra_body: dict[str, object] | None = None,
    ):
        """
        Args:
            base_url: Base URL of an OpenAI-compatible server (e.g. ``vllm serve``). None uses
                the OpenAI API.
            system_role: Role that system messages are sent as. The OpenAI API expects
                ``developer``; most OpenAI-compatible servers expect ``system``.
            default_max_tokens: ``max_tokens`` for calls that do not set one. None leaves it
                to the server.
            extra_body: Extra request fields sent with every call, e.g. vLLM's
                ``chat_template_kwargs``.
        """
        self.model = model
        self.default_max_tokens = default_max_tokens
        self.extra_body = extra_body
        self.system_role = system_role
        self._show_progress = show_progress

        if not api_key and not os.environ.get("OPENAI_API_KEY"):
            raise ValueError(
                "No OpenAI API key provided. Pass api_key or set the OPENAI_API_KEY environment variable."
            )

        client_kwargs: dict[str, str] = {}
        if api_key:
            client_kwargs["api_key"] = api_key
        if organization:
            client_kwargs["organization"] = organization
        if base_url:
            client_kwargs["base_url"] = base_url

        self.client = openai.OpenAI(**client_kwargs)

    def _apply_request_defaults(self, params: dict[str, object], max_tokens: int | None) -> None:
        """Set ``max_tokens`` (falling back to the backend default) and the extra request body."""
        effective = max_tokens if max_tokens is not None else self.default_max_tokens
        if effective is not None:
            params["max_tokens"] = effective
        if self.extra_body is not None:
            params["extra_body"] = self.extra_body

    @staticmethod
    def _sanitize_content(text: str) -> str:
        """Strip control characters that break JSON serialization."""
        return "".join(ch for ch in text if ord(ch) >= 0x20 or ord(ch) in (0x0A, 0x09))

    def _prepare_messages(self, messages: list[dict[str, str]]) -> list[dict[str, str]]:
        cleaned = []
        for msg in messages:
            role = self.system_role if msg["role"] == "system" else msg["role"]
            content = self._sanitize_content(msg.get("content", ""))
            cleaned.append({"role": role, "content": content})
        return cleaned

    def send_message(
        self,
        messages: list[dict[str, str]],
        temperature: float = 1.0,
        max_tokens: int | None = None,
        response_format: Type[BaseModel] | None = None,
        **kwargs: object,
    ) -> dict[str, object]:  # Any required: response dict values vary (str, parsed model dicts)
        """Send messages to OpenAI API with retry on rate limit / transient errors."""
        messages = self._prepare_messages(messages)
        params: dict[str, object] = {  # Any required: mixed param types
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }

        self._apply_request_defaults(params, max_tokens)

        backoff = _INITIAL_BACKOFF
        for attempt in range(_MAX_RETRIES):
            try:
                if response_format is not None:
                    params["response_format"] = response_format
                    completion = self.client.chat.completions.parse(**params, **kwargs)
                else:
                    completion = self.client.chat.completions.create(**params, **kwargs)
                break
            except openai.BadRequestError as e:
                logging.error(
                    "BadRequestError with response_format=%s: %s | %d messages",
                    response_format.__name__ if response_format else None,
                    e,
                    len(messages),
                )
                raise
            except (openai.RateLimitError, openai.APIStatusError) as exc:
                if isinstance(exc, openai.APIStatusError) and exc.status_code not in (
                    429,
                    500,
                    502,
                    503,
                ):
                    raise
                if attempt == _MAX_RETRIES - 1:
                    raise
                logging.warning(
                    "OpenAI error (%s), retrying in %ds...",
                    exc.status_code,
                    backoff,
                )
                time.sleep(backoff)
                backoff += 60

        if len(completion.choices) != 1:
            raise ValueError(f"Expected exactly 1 choice, got {len(completion.choices)}")

        if response_format is not None:
            parsed = completion.choices[0].message.parsed
            return parsed.model_dump()

        return {
            "content": completion.choices[0].message.content,
            "role": completion.choices[0].message.role,
        }

    def send_message_stream(
        self,
        messages: list[dict[str, str]],
        temperature: float = 1.0,
        max_tokens: int | None = None,
        **kwargs: object,
    ) -> Generator[str, None, None]:
        """Stream messages from OpenAI API, yielding cumulative content strings."""
        messages = self._prepare_messages(messages)
        params: dict[str, object] = {  # Any required: mixed param types
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "stream": True,
        }

        self._apply_request_defaults(params, max_tokens)

        stream = self.client.chat.completions.create(**params, **kwargs)
        full_content = ""
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                full_content += chunk.choices[0].delta.content
                yield full_content

    def send_batch(
        self,
        batch_messages: list[list[dict[str, str]]],
        temperature: float = 1.0,
        max_tokens: int | None = None,
        response_format: type[BaseModel] | None = None,
        max_concurrency: int = 5,
        max_retries: int = 5,
        **kwargs: object,
    ) -> list[dict[str, object]]:  # Any required: response dict values vary
        """Send multiple message sequences concurrently with rate-limit retry."""
        if not batch_messages:
            return []

        semaphore = asyncio.Semaphore(max_concurrency)

        async def _call(
            async_client: openai.AsyncOpenAI, messages: list[dict[str, str]]
        ) -> dict[str, str]:
            messages = [
                {"role": msg["role"], "content": msg.get("content") or ""} for msg in messages
            ]
            messages = self._prepare_messages(messages)
            params: dict[str, object] = {  # Any required: mixed param types
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
            }
            self._apply_request_defaults(params, max_tokens)

            for attempt in range(max_retries):
                async with semaphore:
                    try:
                        if response_format is not None:
                            params["response_format"] = response_format
                            completion = await async_client.beta.chat.completions.parse(
                                **params, **kwargs
                            )
                            return completion.choices[0].message.parsed.model_dump()
                        completion = await async_client.chat.completions.create(**params, **kwargs)
                        return {
                            "content": completion.choices[0].message.content,
                            "role": completion.choices[0].message.role,
                        }
                    except openai.BadRequestError as e:
                        logging.error(
                            "BadRequestError with response_format=%s: %s | %d messages",
                            response_format.__name__ if response_format else None,
                            e,
                            len(messages),
                        )
                        raise
                    except openai.RateLimitError:
                        wait = 2**attempt
                        logging.warning("Rate limited, retrying in %ds...", wait)
                        await asyncio.sleep(wait)
            if response_format is not None:
                params["response_format"] = response_format
                completion = await async_client.beta.chat.completions.parse(**params, **kwargs)
                return completion.choices[0].message.parsed.model_dump()
            completion = await async_client.chat.completions.create(**params, **kwargs)
            return {
                "content": completion.choices[0].message.content,
                "role": completion.choices[0].message.role,
            }

        async def _run_all() -> list[dict[str, str]]:
            # Created and closed inside the event loop: a client left for garbage collection
            # tries to close its connections after asyncio.run() has closed the loop.
            async with openai.AsyncOpenAI(
                api_key=self.client.api_key,
                organization=self.client.organization,
                base_url=self.client.base_url,
            ) as async_client:
                return await asyncio.gather(*[_call(async_client, msgs) for msgs in batch_messages])

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            return [
                self.send_message(
                    msgs,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    response_format=response_format,
                    **kwargs,
                )
                for msgs in batch_messages
            ]

        try:
            return asyncio.run(_run_all())
        except RuntimeError:
            new_loop = asyncio.new_event_loop()
            asyncio.set_event_loop(new_loop)
            try:
                return new_loop.run_until_complete(_run_all())
            finally:
                new_loop.close()
