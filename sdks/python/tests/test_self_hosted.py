"""wrap(client, self_hosted=True): a client that calls a server the customer
runs (vLLM, Ollama) reports its calls as self_hosted_gpu, so TensorCost files
them under the customer's own GPUs at $0 and not under OpenAI.

The customer says so. The SDK never works it out from the address, since a
private host is often a gateway in front of a paid provider, and it sends
nothing about the address.
"""
from __future__ import annotations

import json
import logging

import pytest

from tensorcost import MissingConfigError, wrap
from tensorcost._applied_mode import openai_provider_for, provider_api_of_url
from tensorcost import _wrap

BASE = dict(api_key="k", base_url="https://tensorcost.example")


@pytest.fixture(autouse=True)
def _fresh_warnings():
    _wrap._reset_warnings()


def test_the_call_is_reported_as_self_hosted_gpu(openai_client, recording_transport):
    openai_client.base_url = "http://10.0.0.12:8000/v1"
    wrap(openai_client, self_hosted=True, **BASE)
    openai_client.chat.completions.create(model="qwen2.5-coder", messages=[])
    obs = recording_transport.observations[0]
    assert obs["provider"] == "self_hosted_gpu"
    assert obs["model"] == "qwen2.5-coder"
    assert (obs["input_tokens"], obs["output_tokens"]) == (12, 34)


def test_nothing_about_the_address_is_sent(openai_client, recording_transport):
    openai_client.base_url = "http://vllm.internal.acme.example:8000/v1"
    wrap(openai_client, self_hosted=True, **BASE)
    openai_client.chat.completions.create(model="qwen2.5-coder", messages=[])
    obs = recording_transport.observations[0]
    assert "acme.example" not in json.dumps(obs, default=str)
    assert "billing_account" not in obs


def test_without_the_option_the_same_client_is_still_openai(openai_client, recording_transport):
    openai_client.base_url = "http://10.0.0.12:8000/v1"
    wrap(openai_client, **BASE)
    openai_client.chat.completions.create(model="qwen2.5-coder", messages=[])
    assert recording_transport.observations[0]["provider"] == "openai"


@pytest.mark.parametrize(
    "url",
    [
        "https://api.openai.com/v1",
        "https://contoso.openai.azure.com/openai",
        "https://contoso.services.ai.azure.com/openai",
        "https://api.anthropic.com",
        "https://bedrock-runtime.us-east-1.amazonaws.com",
        "https://us-central1-aiplatform.googleapis.com/v1",
        "https://generativelanguage.googleapis.com/v1beta/openai",
        # Other paid vendors with an OpenAI-compatible API (review, Dec 22:
        # these were accepted, and their billed calls recorded at $0).
        "https://api.groq.com/openai/v1",
        "https://api.together.xyz/v1",
        "https://api.fireworks.ai/inference/v1",
        "https://openrouter.ai/api/v1",
        "https://api.mistral.ai/v1",
        "https://api.deepinfra.com/v1/openai",
        "https://api.perplexity.ai",
        "https://api.x.ai/v1",
        "https://api.deepseek.com",
        "https://api.cerebras.ai/v1",
        "https://api.sambanova.ai/v1",
        "https://api.ai21.com/studio/v1",
        "https://api.cohere.ai/compatibility/v1",
    ],
)
def test_it_is_refused_on_a_client_that_calls_a_providers_own_api(openai_client, url):
    openai_client.base_url = url
    with pytest.raises(MissingConfigError, match="self_hosted"):
        wrap(openai_client, self_hosted=True, **BASE)
    # Refused before anything was wrapped.
    assert openai_provider_for(openai_client) != "self_hosted_gpu"


def test_it_is_refused_on_a_client_that_is_not_openai_compatible(anthropic_client):
    with pytest.raises(MissingConfigError, match="OpenAI-compatible"):
        wrap(anthropic_client, self_hosted=True, **BASE)


def test_it_only_observes_whatever_layer_was_asked_for_and_says_so_once(openai_client, recording_transport, caplog):
    openai_client.base_url = "http://10.0.0.12:8000/v1"
    with caplog.at_level(logging.WARNING, logger="tensorcost"):
        wrap(
            openai_client,
            self_hosted=True,
            tenant_id="11111111-1111-1111-1111-111111111111",
            max_layer="route",
            proxy_url="https://proxy.tensorcost.example",
            **BASE,
        )
    # The client still points at the customer's server.
    assert openai_client.base_url == "http://10.0.0.12:8000/v1"
    openai_client.chat.completions.create(model="qwen2.5-coder", messages=[])
    assert recording_transport.observations[0]["provider"] == "self_hosted_gpu"
    assert len([r for r in caplog.records if "self_hosted" in r.getMessage()]) == 1


def test_provider_api_of_url():
    assert provider_api_of_url("https://api.openai.com/v1") == "OpenAI"
    assert provider_api_of_url("http://10.0.0.12:8000/v1") is None
    assert provider_api_of_url("https://openai.com.evil.example/v1") is None
    assert provider_api_of_url(None) is None
    assert provider_api_of_url("not a url") is None


def test_it_names_the_vendor_and_still_takes_a_host_that_only_looks_like_one(openai_client):
    openai_client.base_url = "https://api.groq.com/openai/v1"
    with pytest.raises(MissingConfigError, match="Groq"):
        wrap(openai_client, self_hosted=True, **BASE)
    assert provider_api_of_url("https://notgroq.com.internal.example/v1") is None
    assert provider_api_of_url("https://max.ai/v1") is None


def test_a_client_that_takes_no_attribute_is_refused_not_silently_left_as_openai():
    class Frozen:
        __slots__ = ("chat", "completions", "base_url")

        def __init__(self):
            from unittest.mock import MagicMock

            self.chat = MagicMock()
            self.completions = MagicMock()
            self.base_url = "http://10.0.0.12:8000/v1"

    with pytest.raises(MissingConfigError, match="could not be recorded"):
        wrap(Frozen(), self_hosted=True, **BASE)
