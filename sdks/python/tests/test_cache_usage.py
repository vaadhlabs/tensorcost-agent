"""Prompt-cache accounting: input_tokens is everything the model read, and
cached_input_tokens / cache_write_tokens are parts of it, sent only when the
provider reported them."""

from __future__ import annotations

from types import SimpleNamespace
import json
from typing import Any

import pytest

from tensorcost._providers import _anthropic, _bedrock, _openai, _vertex

START_USAGE = {"input_tokens": 50, "cache_read_input_tokens": 9000, "cache_creation_input_tokens": 1000, "output_tokens": 1}


def _anthropic_events(start_usage: dict, delta_usage: dict) -> list:
    return [
        ("message_start", {"type": "message_start", "message": {
            "id": "msg_1", "type": "message", "role": "assistant", "content": [], "model": "claude-haiku-4-5",
            "stop_reason": None, "stop_sequence": None, "usage": start_usage}}),
        ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                           "usage": delta_usage}),
        ("message_stop", {"type": "message_stop"}),
    ]


def _msg(usage: dict) -> dict:
    return {"id": "msg_1", "type": "message", "model": "claude-haiku-4-5", "usage": usage}


def _install(mod: Any, c: Any, t: Any) -> None:
    mod.install(c, t, tenant_id=None, environment=None, connection_id=None)


def _anthropic_obs(client: Any, transport: Any, result: Any, **kw: Any) -> dict:
    client.messages.create.return_value = result
    _install(_anthropic, client, transport)
    out = client.messages.create(model="claude-haiku-4-5", max_tokens=8, messages=[], **kw)
    if kw.get("stream"):
        list(out)
    return transport.observations[-1]


def test_anthropic_non_stream(anthropic_client, recording_transport):
    obs = _anthropic_obs(anthropic_client, recording_transport, _msg(
        {"input_tokens": 50, "cache_read_input_tokens": 9000, "cache_creation_input_tokens": 1000, "output_tokens": 20}))
    assert (obs["input_tokens"], obs["cached_input_tokens"], obs["cache_write_tokens"]) == (10050, 9000, 1000)
    assert obs["output_tokens"] == 20


def _anthropic_stream(start: dict, delta: dict):
    yield {"type": "message_start", "message": {"id": "msg_1", "model": "claude-haiku-4-5", "usage": start}}
    yield {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hi"}}
    yield {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": delta}
    yield {"type": "message_stop"}


def test_anthropic_stream_cache_fields(anthropic_client, recording_transport):
    obs = _anthropic_obs(anthropic_client, recording_transport, _anthropic_stream(START_USAGE, {"output_tokens": 20}), stream=True)
    assert (obs["input_tokens"], obs["cached_input_tokens"], obs["cache_write_tokens"]) == (10050, 9000, 1000)
    assert obs["output_tokens"] == 20


def test_anthropic_stream_totals_on_message_delta(anthropic_client, recording_transport):
    obs = _anthropic_obs(anthropic_client, recording_transport, _anthropic_stream(
        {"input_tokens": 1, "output_tokens": 1},
        {"input_tokens": 50, "cache_read_input_tokens": 9000, "cache_creation_input_tokens": 1000, "output_tokens": 20},
    ), stream=True)
    assert (obs["input_tokens"], obs["cached_input_tokens"], obs["cache_write_tokens"]) == (10050, 9000, 1000)


def test_anthropic_stream_repeating_cache_counts_on_both_events(anthropic_client, recording_transport):
    # Current API repeats the same counts on message_start and message_delta: not added twice.
    obs = _anthropic_obs(anthropic_client, recording_transport,
                         _anthropic_stream(START_USAGE, {**START_USAGE, "output_tokens": 20}), stream=True)
    assert (obs["input_tokens"], obs["cached_input_tokens"], obs["cache_write_tokens"]) == (10050, 9000, 1000)
    assert obs["output_tokens"] == 20


def test_anthropic_stream_without_cache_fields(anthropic_client, recording_transport):
    obs = _anthropic_obs(anthropic_client, recording_transport,
                         _anthropic_stream({"input_tokens": 50, "output_tokens": 1}, {"output_tokens": 20}), stream=True)
    assert obs["input_tokens"] == 50
    assert "cached_input_tokens" not in obs and "cache_write_tokens" not in obs


def _openai_obs(client: Any, transport: Any, result: Any, **kw: Any) -> dict:
    client.chat.completions.create.return_value = result
    _install(_openai, client, transport)
    out = client.chat.completions.create(model="gpt-4o-mini", messages=[], **kw)
    if kw.get("stream"):
        list(out)
    return transport.observations[-1]


def test_openai_non_stream(openai_client, recording_transport):
    obs = _openai_obs(openai_client, recording_transport, {
        "id": "chatcmpl-1", "model": "gpt-4o-mini",
        "usage": {"prompt_tokens": 10000, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 8192}}})
    assert (obs["input_tokens"], obs["cached_input_tokens"]) == (10000, 8192)
    assert "cache_write_tokens" not in obs


def _openai_stream(last_usage):
    yield {"id": "c1", "model": "gpt-4o-mini", "choices": [{"index": 0, "delta": {"content": "Ok."}}]}
    if last_usage is not None:
        yield {"id": "c1", "model": "gpt-4o-mini", "choices": [], "usage": last_usage}


def test_openai_stream_cached_tokens_on_last_chunk(openai_client, recording_transport):
    obs = _openai_obs(openai_client, recording_transport, _openai_stream({
        "prompt_tokens": 10000, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 8192}}), stream=True)
    assert (obs["input_tokens"], obs["cached_input_tokens"]) == (10000, 8192)


def test_openai_stream_without_usage_sends_no_cache_fields(openai_client, recording_transport):
    obs = _openai_obs(openai_client, recording_transport, _openai_stream(None), stream=True)
    assert "cached_input_tokens" not in obs and "cache_write_tokens" not in obs


def test_no_cache_fields_when_the_provider_reports_none(anthropic_client, recording_transport):
    # Anthropic reports 0 for both when nothing was cached: the keys stay absent.
    obs = _anthropic_obs(anthropic_client, recording_transport, _msg(
        {"input_tokens": 50, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0, "output_tokens": 20}))
    assert obs["input_tokens"] == 50
    assert "cached_input_tokens" not in obs and "cache_write_tokens" not in obs


def test_bedrock_converse_cache_fields(bedrock_client, recording_transport):
    # Shape from AWS's Converse reference and prompt-caching guide (read 17 Dec 2026):
    # inputTokens counts only the non-cached tokens, so the total is the sum of the three.
    bedrock_client.converse.return_value = {
        "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
        "usage": {"inputTokens": 50, "outputTokens": 20, "totalTokens": 10070,
                  "cacheReadInputTokens": 9000, "cacheWriteInputTokens": 1000},
        "ResponseMetadata": {"RequestId": "r-1"},
    }
    _bedrock.install(bedrock_client, recording_transport, tenant_id=None, environment=None, connection_id=None)
    bedrock_client.converse(modelId="us.anthropic.claude-sonnet-4-6", messages=[])
    obs = recording_transport.observations[-1]
    assert (obs["input_tokens"], obs["cached_input_tokens"], obs["cache_write_tokens"]) == (10050, 9000, 1000)


def test_bedrock_converse_without_cache_fields(bedrock_client, recording_transport):
    bedrock_client.converse.return_value = {"usage": {"inputTokens": 50, "outputTokens": 20, "totalTokens": 70}}
    _bedrock.install(bedrock_client, recording_transport, tenant_id=None, environment=None, connection_id=None)
    bedrock_client.converse(modelId="m", messages=[])
    obs = recording_transport.observations[-1]
    assert obs["input_tokens"] == 50
    assert "cached_input_tokens" not in obs and "cache_write_tokens" not in obs


def test_vertex_cached_content(vertex_client, recording_transport):
    vertex_client.models.generate_content.return_value = SimpleNamespace(
        usage_metadata=SimpleNamespace(prompt_token_count=1000, candidates_token_count=17, cached_content_token_count=600),
        response_id="r1",
    )
    _vertex.install(vertex_client, recording_transport, tenant_id=None, environment=None, connection_id=None)
    vertex_client.models.generate_content(model="gemini-2.0-flash", contents="hi")
    obs = recording_transport.observations[-1]
    assert (obs["input_tokens"], obs["cached_input_tokens"]) == (1000, 600)
    assert "cache_write_tokens" not in obs


def _invoke(bedrock_client, transport, usage, headers=None):
    import io
    resp = {"body": io.BytesIO(json.dumps({"type": "message", "usage": usage}).encode())}
    if headers:
        resp["ResponseMetadata"] = {"HTTPHeaders": headers}
    bedrock_client.invoke_model.return_value = resp
    _bedrock.install(bedrock_client, transport, tenant_id=None, environment=None, connection_id=None)
    bedrock_client.invoke_model(modelId="us.anthropic.claude-sonnet-4-6")
    return transport.observations[-1]


def test_bedrock_invoke_model_claude_body_adds_cache(bedrock_client, recording_transport):
    obs = _invoke(bedrock_client, recording_transport, {**START_USAGE, "output_tokens": 20})
    assert (obs["input_tokens"], obs["cached_input_tokens"], obs["cache_write_tokens"]) == (10050, 9000, 1000)
    assert obs["output_tokens"] == 20


def test_bedrock_invoke_model_claude_body_without_cache(bedrock_client, recording_transport):
    obs = _invoke(bedrock_client, recording_transport, {"input_tokens": 50, "output_tokens": 20})
    assert obs["input_tokens"] == 50
    assert "cached_input_tokens" not in obs


# Bedrock sets the token-count headers on every InvokeModel response, and AWS
# documents no cache split for them, so a Claude body that reports cache
# reads or writes wins over them. Anything else keeps the headers.
HEADERS = {"x-amzn-bedrock-input-token-count": "50", "x-amzn-bedrock-output-token-count": "20"}


def _invoke_raw(bedrock_client, transport, raw: bytes, headers=None):
    import io
    resp = {"body": io.BytesIO(raw)}
    if headers:
        resp["ResponseMetadata"] = {"HTTPHeaders": headers}
    bedrock_client.invoke_model.return_value = resp
    _bedrock.install(bedrock_client, transport, tenant_id=None, environment=None, connection_id=None)
    out = bedrock_client.invoke_model(modelId="us.anthropic.claude-sonnet-4-6")
    return transport.observations[-1], out


def test_bedrock_invoke_model_headers_and_claude_cache_body_wins(bedrock_client, recording_transport):
    obs = _invoke(bedrock_client, recording_transport, {**START_USAGE, "output_tokens": 20}, headers=HEADERS)
    assert (obs["input_tokens"], obs["cached_input_tokens"], obs["cache_write_tokens"]) == (10050, 9000, 1000)
    assert obs["output_tokens"] == 20


def test_bedrock_invoke_model_headers_and_cache_write_only_body_wins(bedrock_client, recording_transport):
    obs = _invoke(bedrock_client, recording_transport,
                  {"input_tokens": 50, "cache_creation_input_tokens": 4000, "output_tokens": 20}, headers=HEADERS)
    assert (obs["input_tokens"], obs["cache_write_tokens"]) == (4050, 4000)
    assert "cached_input_tokens" not in obs


def test_bedrock_invoke_model_headers_and_claude_body_without_cache(bedrock_client, recording_transport):
    obs = _invoke(bedrock_client, recording_transport, {"input_tokens": 999, "output_tokens": 999}, headers=HEADERS)
    assert (obs["input_tokens"], obs["output_tokens"]) == (50, 20)
    assert "cached_input_tokens" not in obs and "cache_write_tokens" not in obs


@pytest.mark.parametrize("raw", [
    json.dumps({"usage": {"inputTokens": 999, "outputTokens": 999, "cacheReadInputTokens": 7}}).encode(),
    json.dumps({"prompt_token_count": 999, "generation_token_count": 999}).encode(),
    b"not json",
])
def test_bedrock_invoke_model_headers_and_non_claude_body(bedrock_client, recording_transport, raw):
    obs, out = _invoke_raw(bedrock_client, recording_transport, raw, headers=HEADERS)
    assert (obs["input_tokens"], obs["output_tokens"]) == (50, 20)
    assert "cached_input_tokens" not in obs
    assert out["body"].read() == raw


def test_bedrock_invoke_model_caller_still_reads_the_body(bedrock_client, recording_transport):
    raw = json.dumps({"type": "message", "usage": {**START_USAGE, "output_tokens": 20}}).encode()
    obs, out = _invoke_raw(bedrock_client, recording_transport, raw, headers=HEADERS)
    assert obs["cached_input_tokens"] == 9000
    assert out["body"].read() == raw


def test_route_stream_result_unobservable_stream_never_raises_into_the_call():
    from tensorcost._typed_response import route_stream_result
    from tensorcost._usage import anthropic_event_cache

    calls = []
    sentinel = object()  # not a generator, so nothing can observe it

    def finish6(i, o, e, r, m, c):
        calls.append(("six", c))

    assert route_stream_result(None, None, sentinel, None, None, finish6, (), {}, lambda _: None, anthropic_event_cache, True) is sentinel
    assert calls == [("six", (None, None))]

    def finish5(i, o, e, r, m):  # arity mismatch: must fall back, not raise
        calls.append(("five", None))

    assert route_stream_result(None, None, sentinel, None, None, finish5, (), {}, lambda _: None, anthropic_event_cache, True) is sentinel
    assert calls[-1] == ("five", None)

    def boom(*a):
        raise RuntimeError("x")

    assert route_stream_result(None, None, sentinel, None, None, boom, (), {}, lambda _: None, anthropic_event_cache, True) is sentinel
