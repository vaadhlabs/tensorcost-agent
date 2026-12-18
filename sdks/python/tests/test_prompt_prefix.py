"""Prompt prefix hashes: each call reports sha256 hashes of the first 4 KB,
16 KB and 64 KB of its prompt, laid out the way providers cache it, so
TensorCost can estimate what prompt caching would save. Only the hashes
leave the process. The vector file is shared byte for byte with the Node SDK
and the server; every SDK must match every vector."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional, TypedDict

import pytest

from tensorcost import _prompt_prefix
from tensorcost import wrap
from tensorcost._prompt_prefix import (
    PREFIX_RUNG_BYTES,
    canonical_prompt_stream,
    invoke_model_body,
    prompt_prefix_hashes,
    vertex_request_body,
)
from tensorcost._providers import _anthropic, _bedrock, _openai, _vertex

FIXTURES = Path(__file__).parent / "fixtures"
VECTORS_PATH = FIXTURES / "prompt-prefix-vectors.json"
VECTORS = json.loads(VECTORS_PATH.read_text(encoding="utf-8"))

# ObservationService.normalizePromptPrefixHashes, the proxy's rule for keeping the field.
PREFIX_HASH_RE = re.compile(r"^[0-9a-f]{64}$")

POLICY = "Refund policy: answer in plain words and cite the ticket number. " * 80
SECRET = "customer-7731-private-note"


def proxy_keeps(raw: Any) -> bool:
    return (
        isinstance(raw, list)
        and len(raw) <= 3
        and all(isinstance(h, str) and PREFIX_HASH_RE.match(h) for h in raw)
    )


def from_whole_stream(body: Any) -> Optional[list[str]]:
    """The hashes straight from the whole stream, as the server computes them."""
    stream = canonical_prompt_stream(body)
    if stream is None:
        return None
    data = stream.encode("utf-8")
    return [hashlib.sha256(data[:r]).hexdigest() for r in PREFIX_RUNG_BYTES if len(data) >= r]


# ── The shared vectors ──────────────────────────────────────────────────────


def test_the_vector_file_is_the_node_sdks_bytes():
    assert len(VECTORS) >= 16
    node = Path(__file__).parents[2] / "node" / "src" / "__tests__" / "fixtures" / "prompt-prefix-vectors.json"
    if node.exists():
        assert node.read_bytes() == VECTORS_PATH.read_bytes()


@pytest.mark.parametrize("vector", VECTORS, ids=[v["name"] for v in VECTORS])
def test_matches_the_shared_vector(vector):
    assert canonical_prompt_stream(vector["body"]) == vector["stream"]
    assert prompt_prefix_hashes(vector["body"]) == vector["hashes"]


# ── The rules, where Python differs from JavaScript ────────────────────────


def test_numbers_are_written_the_way_javascript_writes_them():
    tools = [1.0, -0.0, 0, 1e-7, 1e21, 1e20, 0.000001, 0.5, -2.5, 123.456, 1.5e300, 5e-324,
             2**60, 2**53, 10**21, 1.2345678901234568e20, float("nan"), float("inf"), True, False, None]
    assert canonical_prompt_stream({"tools": tools}) == (
        "[1,0,0,1e-7,1e+21,100000000000000000000,0.000001,0.5,-2.5,123.456,1.5e+300,5e-324,"
        "1152921504606847000,9007199254740992,1e+21,123456789012345680000,null,null,true,false,null]"
    )


def test_keys_sort_by_code_point_and_strings_escape_as_javascript_does():
    assert canonical_prompt_stream({"tools": {"b": 1, "10": 2, "2": 3, "__proto__": 4, "é": 5}}) == (
        '{"10":2,"2":3,"__proto__":4,"b":1,"é":5}'
    )
    s = 'q"\\\n\t\x01\x7f\u2028é😀/'
    assert canonical_prompt_stream({"system": s}) == '"q\\"\\\\\\n\\t\\u0001\x7f\u2028é😀/"'
    # A lone surrogate is escaped, as JSON.stringify does.
    assert canonical_prompt_stream({"system": "a\ud800b"}) == '"a\\ud800b"'


def test_a_prompt_far_past_64_kb_hashes_as_the_whole_stream_would():
    body = {
        "tools": [{"name": "t", "input_schema": {"type": "object"}}],
        "system": "é" * 300_000,
        "messages": [{"role": "user", "content": "x" * 2_000_000}],
    }
    t0 = time.perf_counter()
    hashes = prompt_prefix_hashes(body)
    elapsed = time.perf_counter() - t0
    assert hashes is not None and len(hashes) == 3
    assert hashes == from_whole_stream(body)
    assert elapsed < 0.25


def test_one_long_string_with_escapes_at_the_cut():
    for pad in (65_534, 65_535, 65_536, 65_537):
        body = {"system": "a" * pad + 'X\n"\x01€' * 10_000}
        assert prompt_prefix_hashes(body) == from_whole_stream(body)
    body = {"system": "€" * 30_000}
    assert prompt_prefix_hashes(body) == from_whole_stream(body)


def test_an_images_bytes_hash_as_the_base64_string_the_provider_receives():
    png = bytes([7]) * 70_000

    def content(data: Any) -> list:
        return [{"role": "user", "content": [{"image": {"format": "png", "source": {"bytes": data}}}, {"text": "what?"}]}]

    as_b64 = {"system": [{"text": POLICY}], "messages": content(base64.b64encode(png).decode())}
    for data in (png, bytearray(png), memoryview(png)):
        as_bytes = {"system": [{"text": POLICY}], "messages": content(data)}
        assert prompt_prefix_hashes(as_bytes) == prompt_prefix_hashes(as_b64)
        assert canonical_prompt_stream(as_bytes) == canonical_prompt_stream(as_b64)
    assert canonical_prompt_stream({"messages": [{"bytes": b"tiny"}]}) == '[{"bytes":"dGlueQ=="}]'


class _Msg(TypedDict):
    role: str
    content: str


class _FakePydantic:
    """Duck-typed like a pydantic v2 model: only model_dump is used."""

    def __init__(self, data: dict, aliases: Optional[dict] = None) -> None:
        self._data = data
        self._aliases = aliases or {}

    def model_dump(self, *, mode: str = "python", exclude_none: bool = False, by_alias: bool = False) -> dict:
        assert mode == "json"
        out = {k: v for k, v in self._data.items() if not (exclude_none and v is None)}
        if by_alias:
            out = {self._aliases.get(k, k): v for k, v in out.items()}
        return out


class NotGiven:
    """Stands in for the provider SDKs' not-given sentinel."""


def test_pydantic_and_typeddict_request_params_hash_like_the_equivalent_dict():
    plain = {
        "model": "m",
        "system": [{"type": "text", "text": POLICY}],
        "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": [{"type": "text", "text": "ok"}]}],
    }
    typed = {
        "model": "m",
        "system": [{"type": "text", "text": POLICY}],
        "messages": [
            _Msg(role="user", content="hi"),
            _FakePydantic({"role": "assistant", "content": [_FakePydantic({"type": "text", "text": "ok", "citations": None})]}),
        ],
        "temperature": NotGiven(),
    }
    assert prompt_prefix_hashes(typed) == prompt_prefix_hashes(plain)
    assert len(prompt_prefix_hashes(plain)) == 1
    # The whole params object as a model.
    assert prompt_prefix_hashes(_FakePydantic(plain)) == prompt_prefix_hashes(plain)
    # Field names go out under their wire names.
    aliased = _FakePydantic({"system_instruction": POLICY}, {"system_instruction": "systemInstruction"})
    assert canonical_prompt_stream({"system": aliased}) == canonical_prompt_stream({"system": {"systemInstruction": POLICY}})


def test_real_pydantic_models_hash_like_the_equivalent_dict():
    pydantic = pytest.importorskip("pydantic")

    class Block(pydantic.BaseModel):
        type: str
        text: str
        citations: Optional[list] = None

    plain = {"system": [{"type": "text", "text": POLICY}], "messages": [{"role": "user", "content": "hi"}]}
    modelled = {"system": [Block(type="text", text=POLICY)], "messages": [{"role": "user", "content": "hi"}]}
    assert prompt_prefix_hashes(modelled) == prompt_prefix_hashes(plain)


class _Explodes:
    def model_dump(self, **_: Any) -> dict:
        raise RuntimeError(SECRET)


def test_unknown_body_shapes_send_no_hashes_and_never_throw():
    circular: dict = {"role": "user"}
    circular["self"] = circular
    shapes: list = [
        None, "a prompt as a bare string", 42, [{"role": "user", "content": "hi"}], object(),
        {"messages": object()}, {"messages": {1: "int key"}}, {"messages": {"a", "set"}},
        {"messages": [_Explodes()]}, _Explodes(), {"messages": circular},
        SimpleNamespace(messages=[{"role": "user", "content": "hi"}]),
    ]
    for shape in shapes:
        out = prompt_prefix_hashes(shape)
        assert out is None or proxy_keeps(out)
    assert prompt_prefix_hashes({"messages": object()}) is None
    assert prompt_prefix_hashes({"messages": [_Explodes()]}) is None
    assert prompt_prefix_hashes("a prompt as a bare string") is None


def test_an_invoke_model_body_is_read_from_its_json_and_not_above_1_mb():
    body = {"system": POLICY, "messages": [{"role": "user", "content": "hi"}]}
    raw = json.dumps(body)
    assert invoke_model_body(raw) == body
    assert invoke_model_body(raw.encode()) == body
    assert invoke_model_body(bytearray(raw.encode())) == body
    assert invoke_model_body("{not json") is None
    assert invoke_model_body(SimpleNamespace(read=lambda: raw)) is None
    assert invoke_model_body(json.dumps({"inputText": "x" * (1024 * 1024)})) is None


def test_a_vertex_request_reads_as_tools_system_messages():
    contents = [{"role": "user", "parts": [{"text": "hi"}]}]
    tools = [{"functionDeclarations": [{"name": "f"}]}]
    as_dict = {"model": "g", "contents": contents, "config": {"system_instruction": POLICY, "tools": tools}}
    as_model = {
        "model": "g", "contents": contents,
        "config": _FakePydantic({"system_instruction": POLICY, "tools": tools, "temperature": None},
                                {"system_instruction": "systemInstruction"}),
    }
    expected = {"tools": tools, "system": POLICY, "messages": contents}
    assert vertex_request_body(as_dict) == expected
    assert vertex_request_body(as_model) == expected
    assert vertex_request_body({"model": "g", "contents": "hi"}) == {"messages": "hi"}
    assert vertex_request_body("gemini") is None


# ── On the wire ─────────────────────────────────────────────────────────────

MESSAGE = {"id": "msg_1", "type": "message", "model": "claude-haiku-4-5",
           "usage": {"input_tokens": 900, "output_tokens": 5}}
CHAT = {"id": "chatcmpl-1", "model": "gpt-4.1-mini", "usage": {"prompt_tokens": 900, "completion_tokens": 2}}
ASK_CLAUDE = {
    "model": "claude-haiku-4-5",
    "max_tokens": 20,
    "system": [{"type": "text", "text": POLICY, "cache_control": {"type": "ephemeral"}}],
    "messages": [{"role": "user", "content": f"Ticket {SECRET}: where is my refund?"}],
}
ASK_GPT = {
    "model": "gpt-4.1-mini",
    "messages": [{"role": "system", "content": POLICY}, {"role": "user", "content": f"Ticket {SECRET}: refund?"}],
}


def _install(mod: Any, client: Any, transport: Any, **kw: Any) -> None:
    mod.install(client, transport, tenant_id=None, environment=None, connection_id=None, **kw)


def _no_secret(transport: Any) -> None:
    sent = json.dumps(transport.observations)
    assert SECRET not in sent
    assert "Refund policy" not in sent


def test_anthropic_sends_the_hashes_of_its_params(anthropic_client, recording_transport):
    anthropic_client.messages.create.return_value = MESSAGE
    _install(_anthropic, anthropic_client, recording_transport)
    anthropic_client.messages.create(**ASK_CLAUDE)
    obs = recording_transport.observations[-1]
    assert obs["prompt_prefix_hashes"] == from_whole_stream(ASK_CLAUDE)
    assert len(obs["prompt_prefix_hashes"]) == 1
    _no_secret(recording_transport)


def test_openai_chat_sends_the_hashes_of_its_params(openai_client, recording_transport):
    openai_client.chat.completions.create.return_value = CHAT
    _install(_openai, openai_client, recording_transport)
    openai_client.chat.completions.create(**ASK_GPT)
    obs = recording_transport.observations[-1]
    assert obs["prompt_prefix_hashes"] == from_whole_stream(ASK_GPT)
    _no_secret(recording_transport)


def test_a_prompt_too_short_to_cache_sends_an_empty_list(openai_client, recording_transport):
    openai_client.chat.completions.create.return_value = CHAT
    _install(_openai, openai_client, recording_transport)
    openai_client.chat.completions.create(model="gpt-4.1-mini", messages=[{"role": "user", "content": "hi"}])
    assert recording_transport.observations[-1]["prompt_prefix_hashes"] == []


def test_legacy_completions_send_none(openai_client, recording_transport):
    _install(_openai, openai_client, recording_transport)
    openai_client.completions.create(model="gpt-3.5-turbo-instruct", prompt=POLICY)
    assert "prompt_prefix_hashes" not in recording_transport.observations[-1]


def test_a_failed_call_sends_none(anthropic_client, recording_transport):
    anthropic_client.messages.create.side_effect = RuntimeError("provider said no")
    _install(_anthropic, anthropic_client, recording_transport)
    with pytest.raises(RuntimeError):
        anthropic_client.messages.create(**ASK_CLAUDE)
    obs = recording_transport.observations[-1]
    assert obs["status"] == "error"
    assert "prompt_prefix_hashes" not in obs


def test_a_body_the_hasher_cant_read_the_call_goes_through(anthropic_client, recording_transport):
    anthropic_client.messages.create.return_value = MESSAGE
    _install(_anthropic, anthropic_client, recording_transport)
    out = anthropic_client.messages.create(**dict(ASK_CLAUDE, messages=[_Explodes()]))
    assert out == MESSAGE
    obs = recording_transport.observations[-1]
    assert obs["status"] == "success"
    assert "prompt_prefix_hashes" not in obs
    assert SECRET not in json.dumps(obs)


def test_bedrock_converse_and_invoke_model(bedrock_client, recording_transport):
    _install(_bedrock, bedrock_client, recording_transport)
    converse = {
        "modelId": "us.anthropic.claude-sonnet-4-6",
        "system": [{"text": POLICY}, {"cachePoint": {"type": "default"}}],
        "messages": [{"role": "user", "content": [{"text": SECRET}]}],
        "toolConfig": {"tools": [{"toolSpec": {"name": "lookup", "inputSchema": {"json": {"type": "object"}}}}]},
    }
    bedrock_client.converse(**converse)
    assert recording_transport.observations[-1]["prompt_prefix_hashes"] == from_whole_stream(converse)
    assert len(from_whole_stream(converse)) == 1

    invoke = {"anthropic_version": "bedrock-2023-05-31", "system": POLICY, "messages": [{"role": "user", "content": SECRET}]}
    for body in (json.dumps(invoke), json.dumps(invoke).encode()):
        bedrock_client.invoke_model.return_value = {"body": __import__("io").BytesIO(b'{"usage":{}}')}
        bedrock_client.invoke_model(modelId="m", body=body)
        assert recording_transport.observations[-1]["prompt_prefix_hashes"] == from_whole_stream(invoke)
    bedrock_client.invoke_model.return_value = {"body": __import__("io").BytesIO(b'{"usage":{}}')}
    bedrock_client.invoke_model(modelId="m", body=SimpleNamespace(read=lambda: b"{}"))
    assert "prompt_prefix_hashes" not in recording_transport.observations[-1]
    bedrock_client.converse_stream(**converse)
    assert recording_transport.observations[-1]["prompt_prefix_hashes"] == from_whole_stream(converse)
    _no_secret(recording_transport)


def test_vertex_generate_content(vertex_client, recording_transport):
    _install(_vertex, vertex_client, recording_transport)
    contents = [{"role": "user", "parts": [{"text": SECRET}]}]
    config = _FakePydantic({"system_instruction": POLICY}, {"system_instruction": "systemInstruction"})
    vertex_client.models.generate_content(model="gemini-2.5-flash", contents=contents, config=config)
    vertex_client.models.generate_content_stream(model="gemini-2.5-flash", contents=contents, config=config)
    expected = from_whole_stream({"system": POLICY, "messages": contents})
    assert len(expected) == 1
    assert [o["prompt_prefix_hashes"] for o in recording_transport.observations] == [expected, expected]
    _no_secret(recording_transport)


# ── Turning it off ──────────────────────────────────────────────────────────


@pytest.fixture
def hasher_calls(monkeypatch: pytest.MonkeyPatch) -> list:
    calls: list = []
    real = _prompt_prefix.prompt_prefix_hashes

    def spy(body: Any) -> Any:
        calls.append(body)
        return real(body)

    monkeypatch.setattr(_prompt_prefix, "prompt_prefix_hashes", spy)
    return calls


def test_opt_out_never_calls_the_hasher(
    anthropic_client, openai_client, bedrock_client, vertex_client, recording_transport, hasher_calls,
):
    anthropic_client.messages.create.return_value = MESSAGE
    openai_client.chat.completions.create.return_value = CHAT
    for client in (anthropic_client, openai_client, bedrock_client, vertex_client):
        wrap(client, api_key="k", base_url="https://x", tenant_id="t", prompt_hashes=False)
    anthropic_client.messages.create(**ASK_CLAUDE)
    openai_client.chat.completions.create(**ASK_GPT)
    bedrock_client.converse(modelId="m", system=[{"text": POLICY}], messages=[])
    vertex_client.models.generate_content(model="g", contents=POLICY)
    assert len(recording_transport.observations) == 4
    for obs in recording_transport.observations:
        assert "prompt_prefix_hashes" not in obs
    assert hasher_calls == []


def test_on_by_default(anthropic_client, recording_transport, hasher_calls):
    anthropic_client.messages.create.return_value = MESSAGE
    wrap(anthropic_client, api_key="k", base_url="https://x", tenant_id="t")
    anthropic_client.messages.create(**ASK_CLAUDE)
    assert len(hasher_calls) == 1
    assert recording_transport.observations[-1]["prompt_prefix_hashes"] == from_whole_stream(ASK_CLAUDE)


# ── The proxy ───────────────────────────────────────────────────────────────


def test_observation_with_hashes_is_accepted_by_the_current_proxy_dto(anthropic_client, recording_transport):
    anthropic_client.messages.create.return_value = MESSAGE
    _install(_anthropic, anthropic_client, recording_transport)
    anthropic_client.messages.create(**dict(ASK_CLAUDE, system="y" * 70 * 1024))
    anthropic_client.messages.create(**ASK_CLAUDE)
    anthropic_client.messages.create(**dict(ASK_CLAUDE, system="short", messages=[{"role": "user", "content": "hi"}]))
    sent = [o["prompt_prefix_hashes"] for o in recording_transport.observations]
    assert [len(h) for h in sent] == [3, 1, 0]
    assert all(proxy_keeps(h) for h in sent)
    assert all(proxy_keeps(v["hashes"]) for v in VECTORS if v["hashes"] is not None)
