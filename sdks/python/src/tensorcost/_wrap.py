"""The :func:`wrap` entry point — the entire public API of this SDK."""

from __future__ import annotations

import dataclasses
import logging
from typing import Literal, Optional, TypeVar

from ._applied_mode import mark_self_hosted, openai_provider_for, provider_api_of_url
from ._attribution import attach_with_meta
from ._billing_account import client_base_url
from ._circuit import CircuitBreaker
from ._config import MissingConfigError, resolve_config
from ._layer import PROXY_HEADERS_TIMEOUT_S, ControlLayer, layer_rank, needs_admit, needs_proxy_url
from ._providers import _anthropic, _bedrock, _openai, _vertex
from ._providers._detect import detect_provider
from ._retry import RetryConfig
from ._runtime import get_shared_runtime, warmup_shared_runtime
from ._telemetry import LifecycleEventCallback

T = TypeVar("T")

_log = logging.getLogger("tensorcost")
_warned: set[str] = set()


def _warn_once(key: str, message: str) -> None:
    if key in _warned:
        return
    _warned.add(key)
    _log.warning(message)


def _reset_warnings() -> None:
    _warned.clear()


def _no_tenant_error(layer: str) -> MissingConfigError:
    # Every layer talks to TensorCost with a short-lived token, and the token
    # exchange needs the tenant id. Without one: no token, no /admit, no proxy
    # call, no observation, and every call goes straight to the provider.
    # Through 1.4.0 that happened silently, whatever max_layer said.
    return MissingConfigError(
        f"TensorCost max_layer '{layer}' needs your tenant id, and none is set, so the SDK "
        "could never check a call: stops, caps and budgets would not be enforced. Pass "
        "tenant_id=... to wrap() or set TENSORCOST_TENANT_ID. The console shows it under "
        "Connect › SDK setup, in the TENSORCOST_TENANT_ID line of the env block."
    )

def _steer_route_error(provider: str, max_layer: str) -> MissingConfigError:
    return MissingConfigError(
        f"TensorCost max_layer '{max_layer}' is not supported for {provider} clients. "
        "Bedrock and Vertex use provider-native signing that cannot be intercepted at "
        "the proxy layer. Use max_layer 'govern' or lower for telemetry, or wrap an "
        "OpenAI / Anthropic client for steer/route.",
    )


def wrap(
    client: T,
    *,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    tenant_id: Optional[str] = None,
    environment: Optional[str] = None,
    connection_id: Optional[str] = None,
    application: Optional[str] = None,
    tags: Optional[list[str] | str] = None,
    customer: Optional[str] = None,
    feature: Optional[str] = None,
    agent_id: Optional[str] = None,
    workflow_id: Optional[str] = None,
    team_id: Optional[str] = None,
    fail_open: bool = True,
    max_layer: Optional[ControlLayer] = None,
    applied_mode: bool = False,
    proxy_url: Optional[str] = None,
    retry: Optional[RetryConfig] = None,
    timeout_s: float = 60.0,
    headers_timeout_s: float = PROXY_HEADERS_TIMEOUT_S,
    idle_timeout_s: float = 30.0,
    on_lifecycle_event: Optional[LifecycleEventCallback] = None,
    fail_open_enabled: bool = True,
    provider_api_key: Optional[str] = None,
    max_buffered_observations: Optional[int] = None,
    max_buffered_bytes: Optional[int] = None,
    flush_on_exit: Optional[bool] = None,
    spool_dir: Optional[str] = None,
    spool_max_bytes: Optional[int] = None,
    prompt_hashes: bool = True,
    self_hosted: bool = False,
    region: Optional[str] = None,
) -> T:
    """Wrap an OpenAI, Anthropic, Bedrock-runtime, or Vertex AI client.

    Observation delivery (shared by every wrap() with the same base_url,
    tenant_id and api_key; the first to create the transport decides):

    * ``max_buffered_observations`` / ``max_buffered_bytes``: how many
      failed observations wait in memory to be retried (default 10 000 /
      32 MiB). Past that the oldest is dropped, or spooled, and counted in
      ``observation_stats().dropped``. Each is retried for up to an hour.
    * ``flush_on_exit``: drain for up to 2 s at interpreter exit (default
      True; ``TENSORCOST_FLUSH_ON_EXIT=0`` turns it off). Serverless
      functions are frozen rather than exited: call ``flush_observations()``.
    * ``spool_dir`` / ``spool_max_bytes``: opt-in disk spool (falls back to
      ``TENSORCOST_SPOOL_DIR``; 64 MiB cap). Observations that would be
      dropped, or are still undelivered at exit, are written there as JSONL
      and replayed on the next start.

    ``prompt_hashes``: send hashes of each request's opening so TensorCost
    can estimate what prompt caching would save, and a hash of what each call
    of a run was about so it can notice a run stuck in a loop (default True).
    Only the hashes leave the process; False skips all of it.

    ``self_hosted``: set this on a client that calls a model server you run
    yourself (vLLM, Ollama, LM Studio, your own endpoint on your own GPUs).
    Its calls are then recorded under your own GPUs at $0, with their
    tokens: nobody bills such a call, and its cost is the hardware, which
    your GPU fleet's cost already carries. Without it an OpenAI-compatible
    client is recorded under OpenAI whatever it calls.

    Only you can say this. The SDK does not work it out from the address and
    sends nothing about the address: a private host is often a gateway in
    front of a paid provider, and filing that at $0 would hide real spend.
    For the same reason wrap() refuses the option on a client that calls a
    provider's own API, and on a client that isn't OpenAI-compatible. A
    self-hosted client is observed only: TensorCost's proxy sends nothing to
    an address that isn't a provider's, so stops, caps and routing do not
    apply to it.

    ``region``: the Azure region an AzureOpenAI client's deployments run in,
    such as "swedencentral". Set it when your workspace has a compliance
    profile that limits regions: at govern, that profile refuses a call whose
    region it isn't told, and an Azure address doesn't name its region. Leave
    it out for a Global or Data Zone deployment, which can run in other regions. Other
    clients don't use it, and wrap() warns if it is set on one.
    """
    config = resolve_config(
        api_key=api_key,
        base_url=base_url,
        tenant_id=tenant_id,
        environment=environment,
        connection_id=connection_id,
        application=application,
        tags=tags,
        customer=customer,
        feature=feature,
        agent_id=agent_id,
        workflow_id=workflow_id,
        team_id=team_id,
        fail_open=fail_open,
        max_layer=max_layer,
        applied_mode=applied_mode,
        proxy_url=proxy_url,
        retry=retry,
        timeout_s=timeout_s,
        headers_timeout_s=headers_timeout_s,
        idle_timeout_s=idle_timeout_s,
        on_lifecycle_event=on_lifecycle_event,
        fail_open_enabled=fail_open_enabled,
        provider_api_key=provider_api_key,
        max_buffered_observations=max_buffered_observations,
        max_buffered_bytes=max_buffered_bytes,
        flush_on_exit=flush_on_exit,
        spool_dir=spool_dir,
        spool_max_bytes=spool_max_bytes,
    )

    if config.max_layer == "off":
        return client

    provider = detect_provider(client)

    if self_hosted:
        if provider != "openai":
            what = {"anthropic": "an Anthropic", "bedrock": "a Bedrock", "vertex": "a Vertex"}.get(provider, provider)
            raise MissingConfigError(
                "TensorCost self_hosted is for OpenAI-compatible clients, the kind vLLM, Ollama and "
                f"LM Studio are called with. This is {what} client, so its calls go to that provider. "
                "Remove self_hosted for this client."
            )
        api = provider_api_of_url(client_base_url(client))
        if api is not None:
            raise MissingConfigError(
                f"TensorCost self_hosted is set on a client that calls {api}'s own API. That call is "
                f"billed by {api}, so recording it as your own hardware at $0 would hide what it costs. "
                "Remove self_hosted for this client, or point the client at your own server."
            )
        if not mark_self_hosted(client):
            raise MissingConfigError(
                "TensorCost self_hosted could not be recorded on this client: it takes no new "
                "attribute, so its calls would still be reported as OpenAI's. Wrap a plain "
                "openai.OpenAI client, or remove self_hosted."
            )
        if layer_rank(config.max_layer) > layer_rank("observe"):
            _warn_once(
                "self-hosted-observe",
                f"tensorcost: self_hosted clients are observed only, so max_layer '{config.max_layer}' has "
                "no effect on this client. TensorCost's proxy sends nothing to an address that isn't a "
                "provider's, so stops, caps and routing are not applied to calls to your own server.",
            )
        config = dataclasses.replace(config, max_layer="observe", applied_mode=False)

    region = (region or "").strip() or None
    if region and not (provider == "openai" and openai_provider_for(client) == "azure_openai"):
        _warn_once(
            "region-unused",
            "tensorcost: region is only used on an AzureOpenAI client, so it has no effect on this one.",
        )
        region = None

    if needs_proxy_url(config.max_layer) and provider in ("bedrock", "vertex"):
        raise _steer_route_error(provider, config.max_layer)

    if not config.tenant_id:
        if needs_admit(config.max_layer):
            raise _no_tenant_error(config.max_layer)
        _warn_once(
            "no-tenant",
            "tensorcost: no tenant id is set (tenant_id or TENSORCOST_TENANT_ID), so the SDK "
            "can't get a token and no observations reach TensorCost. Calls are not affected. "
            "The console shows the id under Connect › SDK setup.",
        )

    # Bedrock and Vertex have no /admit check yet: govern is accepted but only
    # observes. Said once, so nobody believes a cap is enforced there.
    if provider in ("bedrock", "vertex") and needs_admit(config.max_layer):
        name = "Bedrock" if provider == "bedrock" else "Vertex"
        _warn_once(
            f"govern-{provider}",
            f"tensorcost: govern isn't available for {name} yet; calls are observed only. "
            "Stops, caps and budgets are not enforced on this client.",
        )

    transport, sdk_layer = get_shared_runtime(config)
    warmup_shared_runtime(config)

    circuit = CircuitBreaker()

    # Anthropic runs at govern at most until the proxy has a Messages route
    # (warns once; see _anthropic.anthropic_layer).
    call_layer: ControlLayer = (
        _anthropic.anthropic_layer(config.max_layer)
        if provider == "anthropic"
        else config.max_layer
    )
    common = dict(
        transport=transport,
        tenant_id=config.tenant_id,
        environment=config.environment,
        connection_id=config.connection_id,
        application=config.application,
        tags=list(config.tags),
        max_layer=call_layer,
        base_url=config.base_url,
        sdk_layer=sdk_layer,
        proxy_url=config.proxy_url,
        retry=config.retry,
        timeout_s=config.timeout_s,
        headers_timeout_s=config.headers_timeout_s,
        on_lifecycle_event=config.on_lifecycle_event,
        fail_open_enabled=config.fail_open_enabled,
        circuit=circuit,
        customer=config.customer,
        feature=config.feature,
        agent_id=config.agent_id,
        workflow_id=config.workflow_id,
        team_id=config.team_id,
        prompt_hashes=prompt_hashes,
    )

    if provider == "openai":
        _openai.install(client, region=region, **common)
        attach_with_meta(client)
    elif provider == "anthropic":
        _anthropic.install(client, **common)
        attach_with_meta(client)
    elif provider == "bedrock":
        _bedrock.install(
            client,
            transport,
            config.tenant_id,
            config.environment,
            config.connection_id,
            applied_mode=config.applied_mode,
            customer=config.customer,
            feature=config.feature,
            agent_id=config.agent_id,
            workflow_id=config.workflow_id,
            application=config.application,
            tags=list(config.tags),
            prompt_hashes=prompt_hashes,
        )
    elif provider == "vertex":
        _vertex.install(
            client,
            transport,
            config.tenant_id,
            config.environment,
            config.connection_id,
            applied_mode=config.applied_mode,
            customer=config.customer,
            feature=config.feature,
            agent_id=config.agent_id,
            workflow_id=config.workflow_id,
            application=config.application,
            tags=list(config.tags),
            prompt_hashes=prompt_hashes,
        )

    setattr(client, "_tensorcost_transport", transport)
    setattr(client, "_tensorcost_circuit", circuit)
    return client
