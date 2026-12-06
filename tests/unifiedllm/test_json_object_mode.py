# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``structured_output: json_object`` for endpoints that reject ``json_schema``.

DeepSeek (chat and reasoner) answers a ``json_schema`` response_format with
"This response_format type is unavailable now" but accepts ``json_object``. In that
mode the schema has to travel in the prompt; these checks pin the request shape.
"""

from __future__ import annotations

import json

import httpx
import pytest
from pydantic import BaseModel

from nooa.unifiedllm.registry import client_from_config
from nooa.unifiedllm.unifiedllm import (
    CompletionClient,
    ResponsesClient,
    RetryConfig,
    _ClientHttp,
    _json_object_request,
)
from tests.unifiedllm.connect.connect_http import response_body


class _Verdict(BaseModel):
    label: str
    confidence: float


def test_json_object_request_sends_json_mode_and_schema_last():
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]

    sent, response_format = _json_object_request(messages, _Verdict)

    assert response_format == {"type": "json_object"}
    assert sent[:2] == messages  # cacheable prefix untouched
    assert sent[-1]["role"] == "system"
    schema_text = sent[-1]["content"].split("\n", 1)[1]
    assert json.loads(schema_text) == _Verdict.model_json_schema()
    assert "JSON" in sent[-1]["content"]  # DeepSeek's JSON mode requires the word in the prompt


def test_json_object_request_does_not_mutate_caller_messages():
    messages = [{"role": "user", "content": "hi"}]
    _json_object_request(messages, _Verdict)
    assert messages == [{"role": "user", "content": "hi"}]


def test_client_consumes_structured_output_instead_of_forwarding_it():
    client = CompletionClient("openai/fast", api_base="http://x", structured_output="json_object")
    assert client.structured_output == "json_object"
    assert "structured_output" not in client.config


def test_client_defaults_to_json_schema():
    assert CompletionClient("openai/fast", api_base="http://x").structured_output == "json_schema"


def test_client_rejects_unknown_structured_output():
    with pytest.raises(ValueError, match="structured_output"):
        CompletionClient("openai/fast", api_base="http://x", structured_output="xml")


def test_registry_forwards_structured_output_to_completion_client():
    client = client_from_config(
        "ds", {"model_name": "deepseek/deepseek-chat", "structured_output": "json_object"}
    )
    assert isinstance(client, CompletionClient)
    assert client.structured_output == "json_object"
    assert "structured_output" not in client.config


def test_responses_client_never_forwards_structured_output():
    client = ResponsesClient("openai/gpt-5-mini", structured_output="json_schema")
    assert "structured_output" not in client.config
    with pytest.raises(ValueError, match="CompletionClient only"):
        ResponsesClient("openai/gpt-5-mini", structured_output="json_object")


def test_client_rejects_json_object_with_anthropic_native_output():
    with pytest.raises(ValueError, match="cannot be combined"):
        CompletionClient(
            "openai/fast",
            api_base="http://x",
            structured_output="json_object",
            structured_output_mode="anthropic",
        )


@pytest.fixture
def sent_bodies(monkeypatch):
    """Bodies of the chat requests the client really sends, answered with one verdict."""
    import litellm
    from litellm.caching.llm_caching_handler import LLMClientCache

    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    bodies = []

    def respond(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=response_body("chat", '{"label":"ok","confidence":0.9}'))

    transport = httpx.MockTransport(respond)
    monkeypatch.setattr(
        _ClientHttp,
        "_httpx_hardening",
        staticmethod(lambda: {"transport": transport, "trust_env": False}),
    )
    return bodies


def _json_mode_client():
    return CompletionClient(
        "openai/deepseek-chat",
        api_key="fake",
        api_base="https://api.test/v1",
        cache_breakpoint=None,
        retry_config=RetryConfig(max_retries=0, rate_limit_extra_retries=0),
        structured_output="json_object",
    )


def _assert_json_mode_request(body):
    assert body["response_format"] == {"type": "json_object"}
    assert body["messages"][0] == {"role": "user", "content": "Judge this."}
    assert body["messages"][-1]["role"] == "system"
    assert json.loads(body["messages"][-1]["content"].split("\n", 1)[1]) == (
        _Verdict.model_json_schema()
    )
    assert "structured_output" not in json.dumps({k: v for k, v in body.items() if k != "messages"})


def test_call_sends_json_mode_and_validates_the_answer(sent_bodies):
    reply = _json_mode_client().call(
        [{"role": "user", "content": "Judge this."}], output_model=_Verdict
    )
    assert reply.parsed == _Verdict(label="ok", confidence=0.9)
    assert len(sent_bodies) == 1
    _assert_json_mode_request(sent_bodies[0])


async def test_acall_sends_json_mode_and_validates_the_answer(sent_bodies):
    reply = await _json_mode_client().acall(
        [{"role": "user", "content": "Judge this."}], output_model=_Verdict
    )
    assert reply.parsed == _Verdict(label="ok", confidence=0.9)
    assert len(sent_bodies) == 1
    _assert_json_mode_request(sent_bodies[0])
