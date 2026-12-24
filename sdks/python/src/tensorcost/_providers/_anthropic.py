"""Anthropic client wrapping.

Intercepts ``client.messages.create``. Same shape and guarantees as the
OpenAI wrapper: metadata-only capture, fail-open on observation errors.

Applied-mode hardening (v0.4.0): messages.create calls route through the
proxy-client module, which handles retries, timeouts, typed errors,
telemetry hooks, and the fail-open circuit breaker.
"""

from __future__ import annotations

import functools
import json
import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from .._admit_client import AdmitOutcome, admit_call
from .._unchecked import (
    admit_error_reason,
    going_unchecked,
    proxy_fallback_reason,
    record_unchecked,
    unchecked_metadata,
)
from .._budget_signals import report_would_refuse
from .._request_options import split_request_options
from .._typed_response import UNTYPED, replay_through_client, route_stream_result
from .._usage import (
    anthropic_event_id,
    anthropic_event_model,
    anthropic_cache_usage,
    anthropic_event_cache,
    anthropic_event_usage,
    cache_fields,
    with_cache_in_input,
    can_observe_stream,
    observe_stream,
    parsed_for_usage,
    response_id_field,
    response_id_of,
    response_model_field,
    response_model_of,
)
from .._compliance_guard import (
    assert_team_scope,
    compliance_stamp_from,
    enforce_in_process_dlp,
)
from .._dlp import extract_anthropic_messages_text
from .._errors import (
    TensorCostComplianceDeniedError,
    TensorCostComplianceTeamMismatchError,
    TensorCostProxyError,
    TensorCostRefusedError,
    TensorCostTimeoutError,
)
from .._attribution import resolve_scope_field
from .._applied_mode import (
    anthropic_provider_auth,
    anthropic_provider_base_url,
)
from .._circuit import CircuitBreaker
from .._claude_host import claude_billing_url, claude_provider_for, claude_region_of
from .._layer import (
    ADMIT_TIMEOUT_S,
    PROXY_HEADERS_TIMEOUT_S,
    ControlLayer,
    code_layer_for_install,
    needs_proxy_url,
)
from .._models import Observation
from .._proxy_client import proxy_request
from .._retry import DEFAULT_RETRY_CONFIG, RetryConfig
from .._sdk_layer import PassthroughSdkLayer, SdkLayerClient
from .._telemetry import LifecycleEventCallback, OnFallbackEvent, emit_event
from .._transport import ObservationTransport, get_token_within
from .._observation_scope import observation_scope
from .._provider_errors import provider_native_error
from .._version import SDK_VERSION as _SDK_VERSION
from .. import _billing_account as _ba
from .. import _loop_fingerprint as _lf
from .. import _prompt_prefix as _pp
_log = logging.getLogger("tensorcost")


_MIN_ADMIT_S = 0.05


def _create_of(client: Any) -> Any:
    return client.messages.create


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _extract_usage(response: Any) -> tuple[int | None, int | None]:
    usage = getattr(response, "usage", None)
    if usage is None and isinstance(response, dict):
        usage = response.get("usage")
    if usage is None:
        return None, None
    if isinstance(usage, dict):
        return usage.get("input_tokens"), usage.get("output_tokens")
    return (
        getattr(usage, "input_tokens", None),
        getattr(usage, "output_tokens", None),
    )


def _extract_cache(response: Any) -> tuple[int | None, int | None]:
    usage = getattr(response, "usage", None)
    if usage is None and isinstance(response, dict):
        usage = response.get("usage")
    return anthropic_cache_usage(usage)


def _post_obs(
    transport: ObservationTransport,
    model: str,
    tenant_id: str | None,
    environment: str | None,
    connection_id: str | None,
    correlation_id: str,
    request_at: str,
    input_tokens: int | None,
    output_tokens: int | None,
    status: str,
    error_message: str | None,
    customer: str | None = None,
    feature: str | None = None,
    agent_id: str | None = None,
    workflow_id: str | None = None,
    application: Optional[str] = None,
    tags: Optional[list] = None,
    billing_account: Optional[str] = None,
    metadata: Optional[dict] = None,
    provider_response_id: Optional[str] = None,
    response_model: Optional[str] = None,
    cache: tuple[int | None, int | None] = (None, None),
    prompt_prefix_hashes: Optional[list] = None,
    loop_fingerprint: Optional[str] = None,
    provider: str = "anthropic",
) -> None:
    obs: dict = {
        "sdk_version": _SDK_VERSION,
        "provider": provider,
        "model": model,
        "operation": "messages",
        "request_at": request_at,
        "response_at": _now_iso(),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        # Reads and writes, as parts of input_tokens; absent when none.
        **cache_fields(cache),
        "cost_usd_cents": None,
        "status": status,
        "error_message": error_message,
        "correlation_id": correlation_id,
        # tenant_id comes from the short-lived JWT — ObservationDto
        # forbidNonWhitelisted rejects it on the wire.
        **({"environment": environment} if environment is not None else {}),
        **({"connection_id": connection_id} if connection_id is not None else {}),
        **({"customer": customer} if customer is not None else {}),
        **({"feature": feature} if feature is not None else {}),
        **({"agent_id": agent_id} if agent_id is not None else {}),
        **({"workflow_id": workflow_id} if workflow_id is not None else {}),
        # Routing-policy scope from wrap(application=, tags=); empty while
        # _observation_scope.SEND is off (1.5.0), see that module.
        **observation_scope(application, tags),
        # Only on calls the SDK made itself; the proxy labels its own.
        **_ba.field(billing_account),
        # admit_unavailable: this call went ahead without an /admit answer.
        **({"metadata": dict(metadata)} if metadata else {}),
        # msg_…: the same call seen by the proxy, a gateway or a cost import
        # is matched to this row on it.
        **response_id_field(provider_response_id),
        # The model the provider ran the call on: for Azure the request's
        # model is the deployment, and the server prices from this one.
        **response_model_field(response_model),
        # Hashes of the request's opening, for estimating prompt-cache savings.
        **_pp.prefix_hashes_field(prompt_prefix_hashes),
        **_lf.loop_fingerprint_field(loop_fingerprint),
    }
    try:
        transport.post(obs)
    except Exception:  # noqa: BLE001
        pass


def _wrap_method(
    bound_method: Any,
    *,
    transport: ObservationTransport,
    tenant_id: str | None,
    environment: str | None,
    connection_id: str | None,
    application: Optional[str] = None,
    tags: Optional[list[str]] = None,
    max_layer: ControlLayer = "observe",
    applied_mode: bool = False,
    proxy_url: Optional[str] = None,
    base_url: str = "https://api.tensorcost.com",
    sdk_layer: Optional[SdkLayerClient] = None,
    client_ref: Optional[Any] = None,
    retry: RetryConfig = DEFAULT_RETRY_CONFIG,
    timeout_s: float = 60.0,
    headers_timeout_s: float = PROXY_HEADERS_TIMEOUT_S,
    on_lifecycle_event: Optional[LifecycleEventCallback] = None,
    fail_open_enabled: bool = True,
    circuit: Optional[CircuitBreaker] = None,
    customer: Optional[str] = None,
    feature: Optional[str] = None,
    agent_id: Optional[str] = None,
    workflow_id: Optional[str] = None,
    team_id: Optional[str] = None,
    prompt_hashes: bool = True,
) -> Any:
    # The cloud for AnthropicBedrock, AnthropicVertex and AnthropicFoundry: on
    # observations and the govern check. The proxy request and the
    # on_fallback event keep "anthropic", the shape of the call.
    provider_name = claude_provider_for(client_ref)
    region = claude_region_of(client_ref)

    @functools.wraps(bound_method)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        eff_agent_id = resolve_scope_field(client_ref, "agent_id", agent_id)
        eff_workflow_id = resolve_scope_field(client_ref, "workflow_id", workflow_id)
        eff_customer = resolve_scope_field(client_ref, "customer", customer)
        eff_feature = resolve_scope_field(client_ref, "feature", feature)
        request_at = _now_iso()
        model = kwargs.get("model") or (args[0] if args else "unknown")
        correlation_id = str(uuid.uuid4())

        layer_client = sdk_layer or PassthroughSdkLayer()
        effective_layer = layer_client.effective_layer(max_layer)

        compliance_stamp: dict[str, Any] = {}
        try:
            assert_team_scope(client_team_id=team_id)
            compliance_snap = None
            if isinstance(layer_client, SdkLayerClient):
                compliance_snap = layer_client.get_compliance_snapshot(effective_layer)
            first_arg = args[0] if args else kwargs
            dlp_result = enforce_in_process_dlp(
                extract_anthropic_messages_text(first_arg),
                compliance_snap,
            )
            compliance_stamp = compliance_stamp_from(compliance_snap, dlp_result)
        except (TensorCostComplianceDeniedError, TensorCostComplianceTeamMismatchError):
            raise
        except Exception:
            pass

        obs_metadata: Optional[dict] = None
        if effective_layer == "govern":
            from .._proxy_client import should_fall_back_to_provider

            # Token exchange and /admit together get ADMIT_TIMEOUT_S.
            admit_started = time.monotonic()
            token_error: Optional[BaseException] = None
            try:
                bearer_token: Optional[str] = get_token_within(transport, ADMIT_TIMEOUT_S)
            except Exception as exc:  # noqa: BLE001
                # Same rule as the proxy path: go around TensorCost only when
                # it is unavailable, and only with fail_open_enabled.
                if not (fail_open_enabled and should_fall_back_to_provider(exc)):
                    raise
                bearer_token = None
                token_error = exc
            remaining = ADMIT_TIMEOUT_S - (time.monotonic() - admit_started)
            if bearer_token is None or remaining < _MIN_ADMIT_S:
                if bearer_token is not None and not fail_open_enabled:
                    raise TensorCostTimeoutError(
                        f"tensorcost: admit budget ({ADMIT_TIMEOUT_S}s) spent on the token exchange",
                        "total",
                    )
                outcome = AdmitOutcome(True, None, unavailable=True, reason=admit_error_reason(token_error))
            else:
                outcome = admit_call(
                    base_url=base_url,
                    bearer_token=bearer_token,
                    max_layer=effective_layer,
                    metadata={
                        "provider": provider_name,
                        "model": str(model),
                        "operation": "messages",
                        "correlation_id": correlation_id,
                        **({"regions": [region]} if region else {}),
                        **({"environment": environment} if environment else {}),
                        **({"connection_id": connection_id} if connection_id else {}),
                        **({"agent_id": eff_agent_id} if eff_agent_id else {}),
                        **({"workflow_id": eff_workflow_id} if eff_workflow_id else {}),
                        **({"customer": eff_customer} if eff_customer else {}),
                        **({"feature": eff_feature} if eff_feature else {}),
                        **({"application": application} if application else {}),
                        **({"tags": ",".join(tags)} if tags else {}),
                        **({"team_id": team_id} if team_id else {}),
                    },
                    fail_open=fail_open_enabled,
                    timeout_s=remaining,
                )
            if not outcome.allowed:
                # admit_call raises every refusal typed by its code; this
                # is only a guard. It used to be a TensorCostProviderError.
                raise TensorCostRefusedError(
                    "tensorcost: request refused at govern layer",
                    status=403,
                    attempt=1,
                )
            if outcome.unavailable:
                obs_metadata = going_unchecked(
                    outcome.reason or "admit_unavailable",
                    on_lifecycle_event=on_lifecycle_event,
                    provider="anthropic",
                    model=str(model),
                    operation="messages",
                    consecutive_failures=circuit.failures if circuit else 0,
                )
            report_would_refuse(
                on_lifecycle_event, outcome.would_refuse,
                provider=provider_name, model=str(model), operation="messages",
            )

        hashed: list = []

        def request_hashes() -> Optional[list]:
            # The request's opening, hashed once after the response from the
            # params this call was given, for estimating prompt-cache savings.
            # Off, the hasher is never called.
            if not prompt_hashes:
                return None
            if not hashed:
                body = kwargs if not args else (args[0] if len(args) == 1 else None)
                hashed.append(_pp.prompt_prefix_hashes(body))
            return hashed[0]

        def call_fingerprint() -> Optional[str]:
            # What this call of a run was about, for spotting a loop.
            if not prompt_hashes or not eff_workflow_id:
                return None
            body = kwargs if not args else (args[0] if len(args) == 1 else None)
            return _lf.loop_fingerprint(eff_workflow_id, str(model), body)

        def post(
            input_tokens: Optional[int],
            output_tokens: Optional[int],
            error: Optional[BaseException] = None,
            billing_account: Optional[str] = None,
            response_id: Optional[str] = None,
            served_model: Optional[str] = None,
            cache: tuple[int | None, int | None] = (None, None),
        ) -> None:
            _post_obs(
                transport, str(model), tenant_id, environment,
                connection_id, correlation_id, request_at, input_tokens, output_tokens,
                "error" if error is not None else "success",
                f"{type(error).__name__}: {error}" if error is not None else None,
                customer=eff_customer, feature=eff_feature,
                agent_id=eff_agent_id, workflow_id=eff_workflow_id,
                application=application, tags=tags,
                billing_account=billing_account,
                metadata=obs_metadata,
                provider_response_id=response_id,
                response_model=served_model,
                cache=cache,
                prompt_prefix_hashes=request_hashes() if error is None else None,
                loop_fingerprint=call_fingerprint() if error is None else None,
                provider=provider_name,
            )

        def call_provider() -> Any:
            _cap = _ba.Capture()

            def account(exc: Optional[BaseException] = None) -> Optional[str]:
                return _ba.account_of_http_call(client_ref, _cap, exc, claude_billing_url(client_ref))

            def call_id(body_id: Optional[str]) -> Optional[str]:
                # AWS bills and logs a Bedrock call by its request id, and
                # knows nothing of the msg_bdrk_ id in the body.
                if provider_name != "bedrock":
                    return body_id
                return _ba.response_header(_cap, "x-amzn-requestid")

            try:
                with _ba.capturing(_cap):
                    response = bound_method(*args, **kwargs)
            except Exception as exc:
                post(None, None, exc, account(exc))
                raise
            billing_account = account()
            if kwargs.get("stream") is True and can_observe_stream(response):
                return observe_stream(
                    response, anthropic_event_usage, anthropic_event_id,
                    lambda i, o, err, rid, m, c: post(i, o, err, billing_account, call_id(rid), m, c),
                    anthropic_event_model, anthropic_event_cache, True,
                )
            parsed = parsed_for_usage(response)
            input_tokens, output_tokens = _extract_usage(parsed)
            cache = _extract_cache(parsed)
            post(
                with_cache_in_input(input_tokens, cache), output_tokens, None, billing_account,
                call_id(response_id_of(parsed)), response_model_of(parsed), cache,
            )
            return response

        # anthropic_layer() pins install() to govern while the proxy has no
        # Messages route, so this branch is only reached by calling
        # _wrap_method directly. Kept in step with the OpenAI one.
        if needs_proxy_url(effective_layer) and proxy_url:
            from .._proxy_client import proxy_request_stream, should_fall_back_to_provider

            provider_url = anthropic_provider_base_url(client_ref) if client_ref else "https://api.anthropic.com"
            provider_auth = anthropic_provider_auth(client_ref) if client_ref else ""

            opts = split_request_options(kwargs)
            body: dict[str, Any] = opts.body
            body["model"] = str(model)
            call_timeout_s = opts.timeout_s or timeout_s
            is_streaming = body.get("stream") is True

            proxy_error: Optional[Exception] = None
            proxy_result: Any = None
            sink: list = []
            fallback_reason: Optional[str] = None

            circuit_was_open = circuit is not None and circuit.should_bypass()
            should_try_proxy = not circuit_was_open
            if circuit_was_open and circuit is not None:
                should_try_proxy = circuit.should_probe()

            if should_try_proxy:
                try:
                    bearer_token = get_token_within(transport, min(headers_timeout_s, call_timeout_s))
                    common = dict(
                        proxy_url=proxy_url,
                        bearer_token=bearer_token,
                        provider_url=provider_url,
                        provider_auth=provider_auth,
                        body=body,
                        model=str(model),
                        provider="anthropic",
                        operation="messages",
                        correlation_id=correlation_id,
                        environment=environment,
                        application=application,
                        tags=tags,
                        customer=eff_customer,
                        feature=eff_feature,
                        agent_id=eff_agent_id,
                        workflow_id=eff_workflow_id,
                        retry=retry,
                        timeout_s=call_timeout_s,
                        headers_timeout_s=headers_timeout_s,
                        on_lifecycle_event=on_lifecycle_event,
                        circuit=circuit,
                        max_layer=effective_layer,
                        fail_open_fast=fail_open_enabled,
                        extra_headers=opts.headers,
                        extra_query=opts.query,
                    )
                    if is_streaming:
                        proxy_result, _decision = proxy_request_stream(**common, raw=True)
                    else:
                        proxy_result, _decision = proxy_request(**common, response_sink=sink)
                except Exception as exc:  # noqa: BLE001
                    if not should_fall_back_to_provider(exc):
                        native = provider_native_error(client_ref, exc, provider_url)
                        if native is exc:
                            raise
                        raise native from exc
                    fallback_reason = proxy_fallback_reason(exc)
                    proxy_error = exc
                finally:
                    if circuit is not None:
                        circuit.release_stuck_probe()
            else:
                fallback_reason = "circuit_open"

            if fallback_reason is not None:
                if not fail_open_enabled:
                    tc_err = (
                        proxy_error
                        if isinstance(proxy_error, TensorCostProxyError)
                        else TensorCostProxyError(
                            str(proxy_error) if proxy_error else "proxy unavailable",
                            root_cause=proxy_error if isinstance(proxy_error, Exception) else None,
                            attempt=1,
                        )
                    )
                    post(None, None, tc_err)
                    raise tc_err

                record_unchecked(fallback_reason)
                obs_metadata = unchecked_metadata(fallback_reason)
                emit_event(
                    on_lifecycle_event,
                    OnFallbackEvent(
                        kind="on_fallback",
                        provider="anthropic",
                        model=str(model),
                        operation="messages",
                        attempt_number=1,
                        elapsed_ms=0.0,
                        consecutive_failures=circuit.failures if circuit else 0,
                        reason=fallback_reason,  # type: ignore[arg-type]
                    ),
                )
                return call_provider()

            if is_streaming:
                return route_stream_result(
                    client_ref, _create_of, proxy_result, anthropic_event_usage, anthropic_event_id,
                    lambda i, o, err, rid, m, c: post(i, o, err, None, rid, m, c), args, kwargs,
                    anthropic_event_model, anthropic_event_cache, True,
                )

            # Proxy success, as anthropic's own Message where we can.
            resp_dict = proxy_result if isinstance(proxy_result, dict) else {}
            input_tokens, output_tokens = _extract_usage(resp_dict)
            cache = _extract_cache(resp_dict)
            post(
                with_cache_in_input(input_tokens, cache), output_tokens, None, None,
                response_id_of(resp_dict), response_model_of(resp_dict), cache,
            )
            resp = sink[0] if sink else None
            typed = replay_through_client(
                client_ref, _create_of, args, kwargs,
                status_code=resp.status_code if resp is not None else 200,
                headers=resp.headers if resp is not None else {"content-type": "application/json"},
                content=resp.content if resp is not None else json.dumps(resp_dict).encode(),
            )
            return proxy_result if typed is UNTYPED else typed

        return call_provider()

    setattr(wrapper, "__tensorcost_wrapped__", True)
    return wrapper


_pin_warned = False


def anthropic_layer(requested: ControlLayer) -> ControlLayer:
    """The layer an Anthropic client actually runs at.

    The proxy has no Anthropic Messages route yet, so steer/route can't put
    the proxy in the request path for Claude. Before 1.5.0 that proxy call
    failed and fail-open sent the call straight to Anthropic, which meant
    nothing could stop a Claude run. Govern runs the pre-call /admit check
    instead, so stops, caps and budgets still apply. One warning per process
    says so.
    """
    global _pin_warned
    if not needs_proxy_url(requested):
        return requested
    if not _pin_warned:
        _pin_warned = True
        _log.warning(
            "tensorcost: max_layer '%s' isn't available for Anthropic clients yet "
            "(the TensorCost proxy has no Anthropic Messages route), so this client "
            "runs in 'govern': every call is checked with /admit before it goes to "
            "Anthropic, which is what lets a run be stopped or capped. Set "
            "max_layer='govern' to silence this warning.",
            requested,
        )
    return "govern"


def _reset_pin_warning() -> None:
    global _pin_warned
    _pin_warned = False


def install(
    client: Any,
    transport: ObservationTransport,
    tenant_id: str | None,
    environment: str | None,
    connection_id: str | None,
    application: Optional[str] = None,
    tags: Optional[list[str]] = None,
    max_layer: ControlLayer = "observe",
    applied_mode: bool = False,
    proxy_url: Optional[str] = None,
    base_url: str = "https://api.tensorcost.com",
    sdk_layer: Optional[SdkLayerClient] = None,
    retry: RetryConfig = DEFAULT_RETRY_CONFIG,
    timeout_s: float = 60.0,
    headers_timeout_s: float = PROXY_HEADERS_TIMEOUT_S,
    on_lifecycle_event: Optional[LifecycleEventCallback] = None,
    fail_open_enabled: bool = True,
    circuit: Optional[CircuitBreaker] = None,
    customer: Optional[str] = None,
    feature: Optional[str] = None,
    agent_id: Optional[str] = None,
    workflow_id: Optional[str] = None,
    team_id: Optional[str] = None,
    prompt_hashes: bool = True,
) -> None:
    """Monkey-patch ``client.messages.create`` in place."""
    code_layer = anthropic_layer(code_layer_for_install(max_layer, applied_mode))
    if code_layer != max_layer:
        applied_mode = False
    messages = getattr(client, "messages", None)
    if messages is None or not callable(getattr(messages, "create", None)):
        return
    original = messages.create
    if getattr(original, "__tensorcost_wrapped__", False):
        return
    messages.create = _wrap_method(
        original,
        transport=transport,
        tenant_id=tenant_id,
        environment=environment,
        application=application,
        tags=tags,
        connection_id=connection_id,
        max_layer=code_layer,
        applied_mode=applied_mode,
        proxy_url=proxy_url,
        base_url=base_url,
        sdk_layer=sdk_layer,
        client_ref=client,
        retry=retry,
        timeout_s=timeout_s,
        headers_timeout_s=headers_timeout_s,
        on_lifecycle_event=on_lifecycle_event,
        fail_open_enabled=fail_open_enabled,
        circuit=circuit,
        customer=customer,
        feature=feature,
        agent_id=agent_id,
        workflow_id=workflow_id,
        team_id=team_id,
        prompt_hashes=prompt_hashes,
    )
    # Response headers for billing_account (_billing_account.py).
    _ba.install_response_hook(client)
