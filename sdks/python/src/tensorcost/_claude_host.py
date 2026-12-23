"""Where a Claude client's calls really go.

``AnthropicBedrock`` and ``AnthropicVertex`` have the plain Anthropic
client's shape, so their calls used to be reported as ``anthropic``: the
spend sat under Anthropic while AWS or Google sent the bill, a budget on
Bedrock or Vertex never saw it, and a compliance profile that limits regions
refused it because Anthropic's own API names none.

``AnthropicFoundry`` is Claude in Microsoft Foundry. Azure bills it, against
the Foundry resource, and LiteLLM and the gateways file it as azure_openai,
so this does too. It has no region: Claude there is only a Global or US Data
Zone deployment.

The address decides, then the class name for a client pointed at a gateway
or a private name. ``AnthropicAWS`` (Claude Platform on AWS) stays
``anthropic``: Anthropic runs it, outside Bedrock. Mirrors the Node SDK's
claude-host.ts.
"""

from __future__ import annotations

import re
from typing import Any, Optional
from urllib.parse import quote, urlsplit

from ._billing_account import client_base_url

_BEDROCK_HOSTS = (
    re.compile(r"bedrock-runtime(?:-fips)?\.([a-z0-9-]+)\.amazonaws\.com(?:\.cn)?"),
    # An interface endpoint: vpce-0ab-1cd.bedrock-runtime.eu-west-1.vpce.amazonaws.com
    re.compile(r"[a-z0-9-]+\.bedrock-runtime(?:-fips)?\.([a-z0-9-]+)\.vpce\.amazonaws\.com"),
    re.compile(r"bedrock-mantle\.([a-z0-9-]+)\.api\.aws"),
)
_VERTEX_HOSTS = (
    re.compile(r"([a-z0-9-]+)-aiplatform\.googleapis\.com"),
    # The eu and us multi-regions.
    re.compile(r"aiplatform\.([a-z]+)\.rep\.googleapis\.com"),
)
# Contracts azure-openai-host.ts: one resource label before the family.
_AZURE_HOST = re.compile(
    r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.(?:openai|cognitiveservices|services\.ai)\.azure\.com"
)
_VERTEX_GLOBAL_HOST = "aiplatform.googleapis.com"

_CLASS_PROVIDERS = {
    "AnthropicBedrock": "bedrock",
    "AnthropicBedrockMantle": "bedrock",
    "AnthropicVertex": "vertex",
    "AnthropicFoundry": "azure_openai",
}


def _host_of(client: Any) -> str:
    try:
        return (urlsplit(client_base_url(client) or "").hostname or "").lower()
    except Exception:  # noqa: BLE001
        return ""


def _first_match(host: str, patterns: "tuple[re.Pattern[str], ...]") -> Optional[str]:
    for p in patterns:
        m = p.fullmatch(host)
        if m:
            return m.group(1)
    return None


def claude_provider_for(client: Any) -> str:
    """``"bedrock"``, ``"vertex"``, ``"azure_openai"`` or ``"anthropic"``: the provider an
    Anthropic-shaped client calls, on observations and the govern check."""
    host = _host_of(client)
    if _first_match(host, _BEDROCK_HOSTS):
        return "bedrock"
    if host == _VERTEX_GLOBAL_HOST or _first_match(host, _VERTEX_HOSTS):
        return "vertex"
    if _AZURE_HOST.fullmatch(host):
        return "azure_openai"
    # The MRO, so a customer's own subclass is still its parent's provider.
    for c in type(client).__mro__:
        name = c.__name__[len("Async"):] if c.__name__.startswith("Async") else c.__name__
        if name in _CLASS_PROVIDERS:
            return _CLASS_PROVIDERS[name]
    return "anthropic"


def claude_region_of(client: Any) -> Optional[str]:
    """The region in the address the client sends to, or None: Vertex's global
    endpoint runs anywhere, an Azure address names none, and a gateway's address says nothing. Never the
    client's own region setting, which an overridden base URL can contradict."""
    host = _host_of(client)
    return _first_match(host, _BEDROCK_HOSTS) or _first_match(host, _VERTEX_HOSTS)


def claude_billing_url(client: Any) -> Optional[str]:
    """The URL that names the call's billing account (_billing_account.py).

    A Vertex client's base URL has no project: the client adds it per
    request, and may only learn it from its credentials on the first one, so
    read this after the call. Built on the global host, since only the
    project is read from it and the multi-region hosts aren't in that rule.
    """
    if claude_provider_for(client) != "vertex":
        return client_base_url(client)
    try:
        project = getattr(client, "project_id", None)
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(project, str) or not project:
        return None
    return f"https://{_VERTEX_GLOBAL_HOST}/v1/projects/{quote(project, safe='')}/"
