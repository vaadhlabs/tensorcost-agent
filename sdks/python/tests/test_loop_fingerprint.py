"""Loop fingerprints: each answered call of a run reports a hash that repeats
when the run makes the same call again. The vector file is shared byte for
byte with the Node SDK and the server; every copy must match every vector."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest

from tensorcost._loop_fingerprint import loop_fingerprint
from tensorcost._providers import _anthropic, _bedrock, _openai, _vertex

VECTORS = json.loads((Path(__file__).parent / "fixtures" / "loop-fingerprint-vectors.json").read_text(encoding="utf-8"))["vectors"]
SECRET = "customer-7731-private-note"
MESSAGES = [{"role": "user", "content": SECRET}]


@pytest.mark.parametrize("v", VECTORS, ids=[v["name"] for v in VECTORS])
def test_matches_the_shared_vector(v):
    assert loop_fingerprint(v["workflow_id"], v["model"], v["body"]) == v["fingerprint"]


class _Model:
    """A pydantic model, as far as the hasher can tell."""

    def __init__(self, data: dict) -> None:
        self._data = data

    def model_dump(self, **_: Any) -> dict:
        return self._data


class _Explodes:
    def model_dump(self, **_: Any) -> dict:
        raise RuntimeError("no")


def test_the_openai_sdks_own_message_objects_read_like_dicts():
    # An agent appends response.choices[0].message to its messages as it came.
    turn = {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]}
    result = {"role": "tool", "tool_call_id": "call_1", "content": "no"}
    plain = loop_fingerprint("r", "m", {"messages": [*MESSAGES, turn, result]})
    assert plain == loop_fingerprint("r", "m", {"messages": [*MESSAGES, _Model(turn), result]})
    assert plain != loop_fingerprint("r", "m", {"messages": [*MESSAGES, result]})


def test_never_raises():
    deep: Any = "x"
    for _ in range(100_000):
        deep = [deep]
    for body in (None, "hi", 4, [], {}, {"messages": []}, {"messages": [{"role": "user", "content": deep}]}):
        assert loop_fingerprint("r", "m", body) is None
    loop_fingerprint("r", "m", {"messages": [_Explodes()]})
    assert loop_fingerprint("r", "m", {"messages": [{"role": "user", "content": "half a pair \ud83d"}]})


def _install(mod: Any, client: Any, transport: Any, **kw: Any) -> None:
    mod.install(client, transport, tenant_id=None, environment=None, connection_id=None, **kw)


def _sent(transport: Any) -> list:
    assert SECRET not in json.dumps(transport.observations, default=str)
    return [o.get("loop_fingerprint") for o in transport.observations]


def _drive(clients: tuple, transport: Any, **kw: Any) -> None:
    openai_client, anthropic_client, bedrock_client, vertex_client = clients
    _install(_openai, openai_client, transport, **kw)
    openai_client.chat.completions.create(model="m", messages=MESSAGES)
    _install(_anthropic, anthropic_client, transport, **kw)
    anthropic_client.messages.create(model="m", max_tokens=5, messages=MESSAGES)
    _install(_bedrock, bedrock_client, transport, **kw)
    bedrock_client.converse(modelId="m", messages=MESSAGES)
    bedrock_client.converse_stream(modelId="m", messages=MESSAGES)
    bedrock_client.invoke_model.return_value = {"body": BytesIO(b'{"usage":{}}')}
    bedrock_client.invoke_model(modelId="m", body=json.dumps({"messages": MESSAGES}))
    _install(_vertex, vertex_client, transport, **kw)
    vertex_client.models.generate_content(model="m", contents=MESSAGES)


@pytest.fixture
def clients(openai_client, anthropic_client, bedrock_client, vertex_client):
    return openai_client, anthropic_client, bedrock_client, vertex_client


def test_every_provider_sends_it_inside_a_run(clients, recording_transport):
    _drive(clients, recording_transport, workflow_id="run-1")
    want = loop_fingerprint("run-1", "m", {"messages": MESSAGES})
    assert want is not None
    assert _sent(recording_transport) == [want] * 6


@pytest.mark.parametrize("kw", [{}, {"workflow_id": "run-1", "prompt_hashes": False}], ids=["outside a run", "hashing off"])
def test_sends_none(kw, clients, recording_transport):
    _drive(clients, recording_transport, **kw)
    assert _sent(recording_transport) == [None] * 6


def test_a_failed_call_sends_none(anthropic_client, recording_transport):
    anthropic_client.messages.create.side_effect = RuntimeError("provider said no")
    _install(_anthropic, anthropic_client, recording_transport, workflow_id="run-1")
    with pytest.raises(RuntimeError):
        anthropic_client.messages.create(model="m", max_tokens=5, messages=MESSAGES)
    assert _sent(recording_transport) == [None]


def test_legacy_completions_follow_the_same_switch(openai_client, recording_transport):
    _install(_openai, openai_client, recording_transport, workflow_id="run-1", prompt_hashes=False)
    openai_client.completions.create(model="m", prompt=SECRET)
    assert _sent(recording_transport) == [None]


def test_legacy_completions_send_it_inside_a_run(openai_client, recording_transport):
    _install(_openai, openai_client, recording_transport, workflow_id="run-1")
    openai_client.completions.create(model="m", prompt=SECRET)
    assert _sent(recording_transport) == [loop_fingerprint("run-1", "m", {"prompt": SECRET})]
