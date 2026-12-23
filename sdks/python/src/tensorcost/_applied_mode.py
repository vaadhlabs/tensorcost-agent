"""Applied-mode (Layer 2) HTTP routing helpers.

When applied_mode=True, chat/completions calls are forwarded through the
TensorCost inference-proxy rather than going straight to the upstream
provider. The proxy decides per-request whether to route or pass through;
the SDK is not involved in that decision.

The two required proxy headers:
  x-tc-provider-url   The original provider's base URL (e.g. "https://api.openai.com").
  x-tc-provider-auth  The auth header value the SDK would have sent to the provider
                      (e.g. "Bearer sk-..." for OpenAI, "sk-ant-..." for Anthropic).

The proxy is OpenAI-API-compatible — the request body is forwarded verbatim,
and the response body is returned verbatim to the caller. The customer's
parsing code sees no difference.

This module is an internal helper; nothing here is part of the public API.
"""

from __future__ import annotations

import re
from typing import Any, Optional

import httpx


# Proxy path appended to proxy_url when routing chat/completions.
PROXY_CHAT_PATH = "/api/inference-proxy/v1/chat/completions"


def build_proxy_headers(
    provider_url: str,
    provider_auth: str,
    correlation_id: str | None = None,
    environment: str | None = None,
    customer: str | None = None,
    feature: str | None = None,
    agent_id: str | None = None,
    workflow_id: str | None = None,
) -> dict[str, str]:
    """Return the custom headers the proxy controller requires.

    Only x-tc-provider-url and x-tc-provider-auth are mandatory; the
    correlation and environment headers are added when present so the
    proxy can tie the request to the observation record and use the
    environment for policy matching.
    """
    headers: dict[str, str] = {
        "x-tc-provider-url": provider_url,
        "x-tc-provider-auth": provider_auth,
    }
    if correlation_id:
        headers["x-tc-correlation-id"] = correlation_id
    if environment:
        headers["x-tc-environment"] = environment
    if customer:
        headers["x-tc-customer"] = customer
    if feature:
        headers["x-tc-feature"] = feature
    if agent_id:
        headers["x-tc-agent-id"] = agent_id
    if workflow_id:
        headers["x-tc-workflow-id"] = workflow_id
    return headers


def openai_provider_auth(client: Any) -> str:
    """Extract the Authorization header value for an OpenAI-style client.

    OpenAI uses "Bearer <api_key>" as the Authorization header.  We
    read the key from the client object rather than re-capturing a
    closure variable so that key rotation on the client instance is
    respected automatically.
    """
    # openai.OpenAI stores the key as client.api_key.
    api_key = getattr(client, "api_key", None)
    if api_key:
        return f"Bearer {api_key}"
    # Fallback: return empty string; the proxy will 400 on an absent auth.
    return ""


def openai_provider_base_url(client: Any) -> str:
    """Return the upstream base URL for an OpenAI-style client.

    openai.OpenAI stores it as client.base_url (an httpx.URL).  We
    coerce to str and strip trailing slash so the proxy gets a clean URL.
    """
    base = getattr(client, "base_url", None)
    if base is not None:
        url = str(base).rstrip("/")
        # openai-python sets base_url to "https://api.openai.com/v1" by
        # default. The proxy expects the provider's plain base (no path),
        # because the proxy appends "/v1/chat/completions" itself.
        # Strip any trailing path component that looks like an API version
        # (i.e. ends with /v1, /v2, etc.) so x-tc-provider-url is always
        # the scheme+host portion. The proxy will receive
        # "https://api.openai.com" and know what path to append.
        import re
        url = re.sub(r"/v\d+$", "", url)
        return url
    return "https://api.openai.com"


# Hosts Azure serves OpenAI models from: classic, AI Services and AI Foundry.
_AZURE_OPENAI_HOSTS = (".openai.azure.com", ".cognitiveservices.azure.com", ".services.ai.azure.com")


def openai_provider_for(client: Any) -> str:
    """``"azure_openai"`` for an Azure OpenAI client, else ``"openai"``.

    ``openai.AzureOpenAI`` subclasses ``openai.OpenAI``, so the wrapper used
    to report its calls as ``"openai"``: Azure spend landed under OpenAI, a
    budget scoped to azure_openai never saw it, and it couldn't be paired
    with the Azure bill line for the same call. Observations and the govern
    check use this; the proxy route is unchanged.
    """
    if client is None:
        return "openai"
    if is_self_hosted(client):
        return "self_hosted_gpu"
    if type(client).__name__ in ("AzureOpenAI", "AsyncAzureOpenAI"):
        return "azure_openai"
    base = getattr(client, "base_url", None)
    url = str(base).lower() if base is not None else ""
    try:
        from urllib.parse import urlparse

        host = urlparse(url).hostname or url
    except Exception:  # pragma: no cover - defensive
        host = url
    return "azure_openai" if any(host.endswith(h) or h in host for h in _AZURE_OPENAI_HOSTS) else "openai"


# The clients wrap() was told call a server the customer runs
# (wrap(self_hosted=True)). Kept by identity, beside the client, so nothing
# is added to the client's own attributes.
_SELF_HOSTED_ATTR = "_tensorcost_self_hosted"


def mark_self_hosted(client: Any) -> bool:
    """Record that ``client`` calls a server the customer runs; its observations then say self_hosted_gpu.

    False when the client takes no new attribute, so nothing was recorded:
    wrap() then refuses, since the calls would go on being reported as openai
    while the customer believes otherwise.
    """
    try:
        setattr(client, _SELF_HOSTED_ATTR, True)
    except Exception:  # noqa: BLE001
        return False
    return is_self_hosted(client)


def is_self_hosted(client: Any) -> bool:
    try:
        return getattr(client, _SELF_HOSTED_ATTR, False) is True
    except Exception:  # noqa: BLE001
        return False


_VERTEX_HOST = re.compile(r"(?:(?:[a-z0-9-]+-)?aiplatform|aiplatform\.[a-z]+\.rep)\.googleapis\.com")
_BEDROCK_HOST = re.compile(r"^bedrock(-runtime)?(-fips)?\.[a-z0-9-]+\.amazonaws\.com$")


def provider_api_of_url(url: Optional[str]) -> Optional[str]:
    """The provider whose own API ``url`` is, or None.

    ``self_hosted`` is refused on such a client: these hosts are never a
    server the customer runs, and a call to one filed at $0 would hide what
    the provider bills for it. The rule runs here, on the customer's
    machine; the address is not sent.
    """
    if not url:
        return None
    try:
        from urllib.parse import urlparse

        host = (urlparse(str(url)).hostname or "").lower()
    except Exception:  # noqa: BLE001
        return None
    if not host:
        return None

    def is_host(domain: str) -> bool:
        return host == domain or host.endswith("." + domain)

    if is_host("openai.com"):
        return "OpenAI"
    if is_host("anthropic.com"):
        return "Anthropic"
    if is_host("openai.azure.com") or is_host("cognitiveservices.azure.com") or is_host("services.ai.azure.com"):
        return "Azure OpenAI"
    if _BEDROCK_HOST.match(host):
        return "AWS Bedrock"
    if _VERTEX_HOST.fullmatch(host):
        return "Google Vertex AI"
    if host == "generativelanguage.googleapis.com":
        return "the Gemini API"
    for domain, vendor in _PAID_VENDOR_HOSTS:
        if is_host(domain):
            return vendor
    return None


# Other inference vendors' own hosts. Each bills the call under the
# customer's account with it, so a client that calls one is not calling the
# customer's own server. The same domains TensorCost treats as a third
# party's (contracts THIRD_PARTY_INFERENCE_HOSTS); keep the two in step.
_PAID_VENDOR_HOSTS = (
    ("groq.com", "Groq"),
    ("together.xyz", "Together AI"),
    ("together.ai", "Together AI"),
    ("fireworks.ai", "Fireworks AI"),
    ("replicate.com", "Replicate"),
    ("deepinfra.com", "DeepInfra"),
    ("perplexity.ai", "Perplexity"),
    ("mistral.ai", "Mistral"),
    ("openrouter.ai", "OpenRouter"),
    ("anyscale.com", "Anyscale"),
    ("cohere.com", "Cohere"),
    ("cohere.ai", "Cohere"),
    ("x.ai", "xAI"),
    ("deepseek.com", "DeepSeek"),
    ("cerebras.ai", "Cerebras"),
    ("sambanova.ai", "SambaNova"),
    ("ai21.com", "AI21"),
)


def anthropic_provider_auth(client: Any) -> str:
    """Extract the x-api-key value for an Anthropic client.

    Anthropic's SDK uses "x-api-key: <key>" rather than Bearer.
    The proxy is responsible for forwarding this in the right header;
    the SDK just surfaces the raw key.  We prefix with the literal
    header name so the proxy can reconstruct the Authorization shape.
    """
    api_key = getattr(client, "api_key", None)
    if api_key:
        # Encode as "x-api-key <key>" so the proxy can distinguish this
        # from OpenAI-style Bearer tokens and set the right header on the
        # upstream call.
        return f"x-api-key {api_key}"
    return ""


def anthropic_provider_base_url(client: Any) -> str:
    """Return the upstream base URL for an Anthropic client."""
    base = getattr(client, "base_url", None)
    if base is not None:
        return str(base).rstrip("/")
    return "https://api.anthropic.com"


def route_via_proxy(
    proxy_url: str,
    bearer_token: str,
    provider_url: str,
    provider_auth: str,
    body: dict[str, Any],
    timeout_s: float = 30.0,
    correlation_id: str | None = None,
    environment: str | None = None,
) -> httpx.Response:
    """POST *body* to the inference-proxy and return the raw httpx.Response.

    This is a synchronous blocking call — it runs on the customer's
    calling thread, same as the original provider call would have.

    The caller is responsible for forwarding the response status and body
    back to the customer's code.
    """
    url = proxy_url.rstrip("/") + PROXY_CHAT_PATH
    headers = {
        "Authorization": f"Bearer {bearer_token}",
        "Content-Type": "application/json",
        **build_proxy_headers(
            provider_url=provider_url,
            provider_auth=provider_auth,
            correlation_id=correlation_id,
            environment=environment,
        ),
    }
    with httpx.Client(timeout=timeout_s) as client:
        return client.post(url, json=body, headers=headers)
