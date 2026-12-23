"""Claude called through AnthropicBedrock and AnthropicVertex is reported
under Bedrock and Vertex, with the region in its address. Mirrors the Node
SDK's claude-cloud.spec.ts; the last tests use the real clients when
``anthropic`` is installed."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from tensorcost import _billing_account as _ba
from tensorcost._admit_client import AdmitOutcome
from tensorcost._claude_host import claude_billing_url, claude_provider_for, claude_region_of
from tensorcost._providers import _anthropic

TENANT = "11111111-1111-1111-1111-111111111111"
EU = "https://bedrock-runtime.eu-west-1.amazonaws.com"
MODEL = "eu.anthropic.claude-sonnet-4-5-20250929-v1:0"
BODY = {
    "id": "msg_bdrk_01", "type": "message", "role": "assistant", "content": [{"type": "text", "text": "hi"}],
    "model": "claude-sonnet-4-5-20250929", "stop_reason": "end_turn", "stop_sequence": None,
    "usage": {"input_tokens": 10, "output_tokens": 5},
}


class Anthropic:
    def __init__(self, base_url: str, **extra: Any) -> None:
        self.base_url = base_url
        self.messages = SimpleNamespace(create=lambda **_kw: BODY)
        self.__dict__.update(extra)


class AnthropicBedrock(Anthropic):
    pass


class AsyncAnthropicBedrock(Anthropic):
    pass


class AnthropicBedrockMantle(Anthropic):
    pass


class AnthropicVertex(Anthropic):
    pass


class AnthropicFoundry(Anthropic):
    pass


class AnthropicAWS(Anthropic):
    pass


class AcmeClaude(AnthropicBedrock):
    pass


@pytest.mark.parametrize(
    "client, provider, region",
    [
        (Anthropic("https://api.anthropic.com"), "anthropic", None),
        (AnthropicBedrock(EU), "bedrock", "eu-west-1"),
        (AnthropicBedrock("https://bedrock-runtime-fips.us-gov-west-1.amazonaws.com"), "bedrock", "us-gov-west-1"),
        (AnthropicBedrock("https://vpce-0ab-1cd.bedrock-runtime.eu-central-1.vpce.amazonaws.com"), "bedrock", "eu-central-1"),
        (AnthropicBedrockMantle("https://bedrock-mantle.us-east-1.api.aws/anthropic"), "bedrock", "us-east-1"),
        (AnthropicVertex("https://europe-west1-aiplatform.googleapis.com/v1"), "vertex", "europe-west1"),
        (AnthropicVertex("https://aiplatform.eu.rep.googleapis.com/v1"), "vertex", "eu"),
        (AnthropicVertex("https://aiplatform.googleapis.com/v1"), "vertex", None),
        (Anthropic(EU), "bedrock", "eu-west-1"),
        # Behind a gateway the class says the provider, and nothing says the region.
        (AnthropicBedrock("https://llm.acme.internal", aws_region="eu-west-1"), "bedrock", None),
        (AsyncAnthropicBedrock("https://llm.acme.internal"), "bedrock", None),
        (AcmeClaude("https://llm.acme.internal"), "bedrock", None),
        (AnthropicVertex("https://llm.acme.internal", region="europe-west1"), "vertex", None),
        (AnthropicFoundry("https://contoso.services.ai.azure.com/anthropic/"), "azure_openai", None),
        (Anthropic("https://contoso.services.ai.azure.com/anthropic"), "azure_openai", None),
        (AnthropicFoundry("https://llm.acme.internal"), "azure_openai", None),
        (Anthropic("https://contoso.services.ai.azure.com.evil.example"), "anthropic", None),
        # Claude Platform on AWS is Anthropic's own service.
        (AnthropicAWS("https://aws-external-anthropic.us-east-1.api.aws"), "anthropic", None),
        (Anthropic("https://bedrock-runtime.eu-west-1.amazonaws.com.evil.example"), "anthropic", None),
        (None, "anthropic", None),
    ],
)
def test_provider_and_region(client, provider, region):
    assert claude_provider_for(client) == provider
    assert claude_region_of(client) == region


def test_a_vertex_project_is_named_once_the_client_knows_it():
    client = AnthropicVertex("https://aiplatform.eu.rep.googleapis.com/v1", project_id=None)
    assert claude_billing_url(client) is None
    client.project_id = "acme-prod"
    assert claude_billing_url(client) == "https://aiplatform.googleapis.com/v1/projects/acme-prod/"


def _govern(monkeypatch, client):
    """Installs the wrapper at govern; returns the admit metadata and observations it sends."""
    admits: list = []
    observations: list = []

    def fake_admit(**kw):
        admits.append(kw["metadata"])
        return AdmitOutcome(True, None)

    monkeypatch.setattr(_anthropic, "admit_call", fake_admit)
    monkeypatch.setattr(_anthropic, "get_token_within", lambda *_a: "tok")
    transport = SimpleNamespace(post=observations.append)
    _anthropic.install(client, transport, TENANT, None, None, max_layer="govern")
    return admits, observations


def _answering(headers, before=lambda: None):
    def create(**_kw):
        before()
        _ba._response_hook(SimpleNamespace(headers=headers))
        return BODY

    return SimpleNamespace(create=create)


def test_a_bedrock_call_is_checked_and_recorded_under_awss_request_id(monkeypatch):
    client = AnthropicBedrock(EU)
    client.messages = _answering({"x-amzn-requestid": "req-1"})
    admits, observations = _govern(monkeypatch, client)
    client.messages.create(model=MODEL, max_tokens=1, messages=[])
    assert (admits[0]["provider"], admits[0]["regions"]) == ("bedrock", ["eu-west-1"])
    assert observations[0]["provider"] == "bedrock"
    assert observations[0]["provider_response_id"] == "req-1"
    assert observations[0]["input_tokens"] == 10


def test_a_bedrock_call_never_sends_the_body_id(monkeypatch):
    client = AnthropicBedrock(EU)
    client.messages = _answering({})
    _, observations = _govern(monkeypatch, client)
    client.messages.create(model=MODEL, max_tokens=1, messages=[])
    assert observations[0]["provider"] == "bedrock"
    assert "provider_response_id" not in observations[0]


def test_a_vertex_call_is_recorded_under_the_project_the_client_resolved(monkeypatch):
    client = AnthropicVertex("https://europe-west1-aiplatform.googleapis.com/v1", project_id=None)
    client.messages = _answering({}, before=lambda: setattr(client, "project_id", "acme-prod"))
    admits, observations = _govern(monkeypatch, client)
    client.messages.create(model="claude-sonnet-4-5@20250929", max_tokens=1, messages=[])
    assert (admits[0]["provider"], admits[0]["regions"]) == ("vertex", ["europe-west1"])
    assert (observations[0]["provider"], observations[0]["billing_account"]) == ("vertex", "acme-prod")
    assert observations[0]["provider_response_id"] == "msg_bdrk_01"


def test_anthropics_own_api_is_unchanged(monkeypatch):
    client = Anthropic("https://api.anthropic.com")
    client.messages = _answering({"anthropic-organization-id": "org-a", "x-amzn-requestid": "no"})
    admits, observations = _govern(monkeypatch, client)
    client.messages.create(model="claude-sonnet-4-5", max_tokens=1, messages=[])
    assert admits[0]["provider"] == "anthropic" and "regions" not in admits[0]
    assert observations[0]["provider"] == "anthropic"
    assert observations[0]["billing_account"] == "org-a"
    assert observations[0]["provider_response_id"] == "msg_bdrk_01"


# ── The real clients ──────────────────────────────────────────────────────


def _http(anthropic, seen, headers):
    lib = pytest.importorskip("httpx2" if int(anthropic.__version__.split(".")[0]) >= 2 else "httpx")

    def handler(request):
        seen.append(str(request.url))
        return lib.Response(200, json=json.loads(json.dumps(BODY)), headers=headers)

    return lib.Client(transport=lib.MockTransport(handler))


def test_the_real_bedrock_client(monkeypatch):
    anthropic = pytest.importorskip("anthropic")
    pytest.importorskip("boto3")
    seen: list = []
    client = anthropic.AnthropicBedrock(
        aws_region="eu-west-1", aws_access_key="test", aws_secret_key="test",
        http_client=_http(anthropic, seen, {"x-amzn-requestid": "req-real"}),
    )
    admits, observations = _govern(monkeypatch, client)
    client.messages.create(model=MODEL, max_tokens=1, messages=[{"role": "user", "content": "hi"}])
    assert seen[0].startswith(EU + "/model/")
    assert (admits[0]["provider"], admits[0]["model"], admits[0]["regions"]) == ("bedrock", MODEL, ["eu-west-1"])
    assert (observations[0]["provider"], observations[0]["provider_response_id"]) == ("bedrock", "req-real")
    assert (observations[0]["model"], observations[0]["input_tokens"]) == (MODEL, 10)


def test_the_real_foundry_client(monkeypatch):
    anthropic = pytest.importorskip("anthropic")
    seen: list = []
    client = anthropic.AnthropicFoundry(resource="contoso", api_key="test", http_client=_http(anthropic, seen, {}))
    admits, observations = _govern(monkeypatch, client)
    client.messages.create(model="support-bot", max_tokens=1, messages=[{"role": "user", "content": "hi"}])
    assert seen == ["https://contoso.services.ai.azure.com/anthropic/v1/messages"]
    assert admits[0]["provider"] == "azure_openai" and "regions" not in admits[0]
    assert (observations[0]["provider"], observations[0]["billing_account"]) == ("azure_openai", "contoso")
    assert (observations[0]["model"], observations[0]["response_model"]) == ("support-bot", BODY["model"])


def test_the_real_vertex_client(monkeypatch):
    anthropic = pytest.importorskip("anthropic")
    pytest.importorskip("google.auth")
    seen: list = []
    client = anthropic.AnthropicVertex(
        region="europe-west1", project_id="acme-prod", access_token="test", http_client=_http(anthropic, seen, {}),
    )
    admits, observations = _govern(monkeypatch, client)
    client.messages.create(model="claude-sonnet-4-5@20250929", max_tokens=1, messages=[{"role": "user", "content": "hi"}])
    assert "/projects/acme-prod/locations/europe-west1/" in seen[0]
    assert (admits[0]["provider"], admits[0]["regions"]) == ("vertex", ["europe-west1"])
    assert (observations[0]["provider"], observations[0]["billing_account"]) == ("vertex", "acme-prod")
