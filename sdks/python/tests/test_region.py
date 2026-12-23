"""wrap(client, region=...): where an AzureOpenAI client's deployments run,
sent on the govern check. Mirrors the Node SDK's region.spec.ts."""

from __future__ import annotations

import pytest

import tensorcost
from tensorcost import _wrap
from tensorcost._admit_client import AdmitOutcome
from tensorcost._providers import _openai

from .conftest import FakeOpenAIClient

TENANT = "11111111-1111-1111-1111-111111111111"


class AzureOpenAI(FakeOpenAIClient):
    """Named as openai's own class, which is how the SDK tells it."""


@pytest.mark.parametrize(
    "client_type, region, want",
    [(AzureOpenAI, " swedencentral ", ["swedencentral"]), (AzureOpenAI, None, None), (FakeOpenAIClient, "swedencentral", None)],
)
def test_only_an_azure_client_sends_its_region(monkeypatch, client_type, region, want):
    sent = []

    def fake_admit(**kw):
        sent.append(kw["metadata"])
        return AdmitOutcome(True, None)

    monkeypatch.setattr(_openai, "admit_call", fake_admit)
    monkeypatch.setattr(_openai, "get_token_within", lambda *_a: "tok")
    monkeypatch.setattr(_openai, "resolve_layer", lambda *_a: ("govern", False))
    client = tensorcost.wrap(client_type(), api_key="k", base_url="http://localhost:1", tenant_id=TENANT, max_layer="govern", region=region)
    client.chat.completions.create(model="gpt-4o", messages=[])
    assert sent[0].get("regions") == want


def test_a_region_on_another_client_is_said_to_do_nothing(monkeypatch):
    said = []
    monkeypatch.setattr(_wrap, "_warn_once", lambda key, message: said.append(key))
    tensorcost.wrap(FakeOpenAIClient(), api_key="k", base_url="http://localhost:1", tenant_id=TENANT, region="swedencentral")
    assert "region-unused" in said
