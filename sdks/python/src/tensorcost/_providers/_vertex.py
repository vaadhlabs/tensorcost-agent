"""Google Vertex AI (google-genai Client, vertexai=True) — observe-only.

The unified ``google.genai.Client`` with ``vertexai=True`` exposes
``client.models.generate_content`` and ``generate_content_stream``. We
monkey-patch those methods on the ``models`` namespace — the same
technique used for OpenAI / Anthropic nested call sites.

Supported operations:
  * ``models.generate_content``        -> operation "vertex.generate_content"
  * ``models.generate_content_stream`` -> operation "vertex.generate_content_stream"

For streaming calls we emit an observation with input_tokens=None,
output_tokens=None, and a note in error_message that per-chunk token
accounting is not yet implemented. We never consume the returned stream.

Token-count extraction (generate_content):
  ``response.usage_metadata.prompt_token_count`` ->
  ``input_tokens``; ``candidates_token_count`` -> ``output_tokens``.

Applied mode:
  Not supported. Vertex uses Application Default Credentials and
  Google-managed transport that cannot be re-routed like HTTP Bearer
  ``base_url`` proxy for OpenAI/Anthropic.
  ``wrap(vertex_client, applied_mode=True)`` raises
  ``MissingConfigError`` immediately, both from :func:`install` here and
  (earlier, so this is defense-in-depth) from ``wrap()`` itself.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from .._models import Observation
from .._transport import ObservationTransport
from .._observation_scope import observation_scope
from .._usage import cache_fields, response_id, response_id_field, vertex_cache_usage
from .._version import SDK_VERSION as _SDK_VERSION
from .. import _billing_account as _ba
from .. import _loop_fingerprint as _lf
from .. import _prompt_prefix as _pp

_APPLIED_MODE_ERROR = (
    "TensorCost applied mode is not supported for Google Vertex AI clients. "
    "Vertex uses Application Default Credentials and Google-managed transport "
    "that cannot be intercepted at the proxy layer. Omit applied_mode (or pass "
    "applied_mode=False) to continue with observe-only mode, or use an OpenAI "
    "/ Anthropic client instead."
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resolve_model(*args: Any, **kwargs: Any) -> str:
    model = kwargs.get("model")
    if model is None and args:
        model = args[0]
    return str(model) if model is not None else "unknown"


def _extract_generate_content_tokens(response: Any) -> "tuple[int | None, int | None]":
    usage = getattr(response, "usage_metadata", None)
    if usage is None and isinstance(response, dict):
        usage = response.get("usage_metadata")
    if usage is None:
        return None, None

    if isinstance(usage, dict):
        return usage.get("prompt_token_count"), usage.get("candidates_token_count")

    prompt = getattr(usage, "prompt_token_count", None)
    candidates = getattr(usage, "candidates_token_count", None)
    return prompt, candidates


def _post_obs(
    transport: ObservationTransport,
    model: str,
    operation: str,
    tenant_id: Optional[str],
    environment: Optional[str],
    connection_id: Optional[str],
    correlation_id: str,
    request_at: str,
    input_tokens: Optional[int],
    output_tokens: Optional[int],
    status: str,
    error_message: Optional[str],
    customer: Optional[str] = None,
    feature: Optional[str] = None,
    agent_id: Optional[str] = None,
    workflow_id: Optional[str] = None,
    application: Optional[str] = None,
    tags: Optional[list] = None,
    billing_account: Optional[str] = None,
    provider_response_id: Optional[str] = None,
    cache: "tuple[int | None, int | None]" = (None, None),
    prompt_prefix_hashes: Optional[list] = None,
    loop_fingerprint: Optional[str] = None,
) -> None:
    obs: Observation = {
        "sdk_version": _SDK_VERSION,
        "provider": "vertex",
        "model": model,
        "operation": operation,
        "request_at": request_at,
        "response_at": _now_iso(),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        # Cache reads and writes, parts of input_tokens; absent when none.
        **cache_fields(cache),
        "cost_usd_cents": None,
        "status": status,
        "error_message": error_message,
        "correlation_id": correlation_id,
        **({"environment": environment} if environment is not None else {}),
        **({"connection_id": connection_id} if connection_id is not None else {}),
        **({"customer": customer} if customer is not None else {}),
        **({"feature": feature} if feature is not None else {}),
        **({"agent_id": agent_id} if agent_id is not None else {}),
        **({"workflow_id": workflow_id} if workflow_id is not None else {}),
        # Routing-policy scope from wrap(application=, tags=); empty while
        # _observation_scope.SEND is off (1.5.0), see that module.
        **observation_scope(application, tags),
        **_ba.field(billing_account),
        **response_id_field(provider_response_id),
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
    operation: str,
    transport: ObservationTransport,
    tenant_id: Optional[str],
    environment: Optional[str],
    connection_id: Optional[str],
    token_extractor: Optional[Callable[[Any], "tuple[int | None, int | None]"]],
    is_streaming: bool,
    customer: Optional[str] = None,
    feature: Optional[str] = None,
    agent_id: Optional[str] = None,
    workflow_id: Optional[str] = None,
    application: Optional[str] = None,
    tags: Optional[list] = None,
    client_ref: Any = None,
    prompt_hashes: bool = True,
) -> Any:
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        request_at = _now_iso()
        model = _resolve_model(*args, **kwargs)
        correlation_id = str(uuid.uuid4())

        try:
            response = bound_method(*args, **kwargs)
        except Exception as exc:
            _post_obs(
                transport, model, operation, tenant_id, environment,
                connection_id, correlation_id, request_at, None, None,
                "error", f"{type(exc).__name__}: {exc}",
                customer=customer, feature=feature,
                agent_id=agent_id, workflow_id=workflow_id,
                application=application, tags=tags,
                billing_account=_ba.billing_account_of_call(_ba.vertex_call_url(client_ref), None),
            )
            raise

        def request_hashes() -> Optional[list]:
            # The request's opening (config tools, system instruction,
            # contents), hashed after the response, for estimating
            # prompt-cache savings. Off, the hasher is never called.
            if not prompt_hashes:
                return None
            return _pp.prompt_prefix_hashes(_pp.vertex_request_body(kwargs))

        def call_fingerprint() -> Optional[str]:
            # What this call of a run was about, for spotting a loop.
            if not prompt_hashes or not workflow_id:
                return None
            body = _pp.vertex_request_body(kwargs)
            return _lf.loop_fingerprint(workflow_id, model, body)

        if is_streaming:
            _post_obs(
                transport, model, operation, tenant_id, environment,
                connection_id, correlation_id, request_at, None, None,
                "success",
                "streaming: per-chunk token accounting not yet implemented",
                customer=customer, feature=feature,
                agent_id=agent_id, workflow_id=workflow_id,
                application=application, tags=tags,
                billing_account=_ba.billing_account_of_call(_ba.vertex_call_url(client_ref), None),
                prompt_prefix_hashes=request_hashes(),
                loop_fingerprint=call_fingerprint(),
            )
            return response

        input_tokens, output_tokens = (
            token_extractor(response) if token_extractor else (None, None)
        )
        usage_meta = getattr(response, "usage_metadata", None)
        if usage_meta is None and isinstance(response, dict):
            usage_meta = response.get("usage_metadata")
        # prompt_token_count already includes the cached part.
        cache = vertex_cache_usage(usage_meta)
        _post_obs(
            transport, model, operation, tenant_id, environment,
            connection_id, correlation_id, request_at, input_tokens,
            output_tokens, "success", None,
            customer=customer, feature=feature,
            agent_id=agent_id, workflow_id=workflow_id,
            application=application, tags=tags,
            billing_account=_ba.billing_account_of_call(_ba.vertex_call_url(client_ref), None),
            # GenerateContentResponse.response_id. A stream isn't read here,
            # so its observation has none.
            provider_response_id=response_id(getattr(response, "response_id", None)),
            cache=cache,
            prompt_prefix_hashes=request_hashes(),
            loop_fingerprint=call_fingerprint(),
        )
        return response

    setattr(wrapper, "__tensorcost_wrapped__", True)
    return wrapper


_METHODS = (
    ("generate_content", "vertex.generate_content", _extract_generate_content_tokens, False),
    ("generate_content_stream", "vertex.generate_content_stream", None, True),
)


def install(
    client: Any,
    transport: ObservationTransport,
    tenant_id: Optional[str],
    environment: Optional[str],
    connection_id: Optional[str],
    applied_mode: bool = False,
    customer: Optional[str] = None,
    feature: Optional[str] = None,
    agent_id: Optional[str] = None,
    workflow_id: Optional[str] = None,
    application: Optional[str] = None,
    tags: Optional[list] = None,
    prompt_hashes: bool = True,
) -> None:
    """Monkey-patch a ``google.genai.Client`` (Vertex mode) ``models`` namespace.

    Raises ``MissingConfigError`` if ``applied_mode=True`` — Vertex does
    not support applied mode (see module docstring).
    """
    if applied_mode:
        from .._config import MissingConfigError

        raise MissingConfigError(_APPLIED_MODE_ERROR)

    models = getattr(client, "models", None)
    if models is None:
        return

    for attr, operation, extractor, is_streaming in _METHODS:
        original = getattr(models, attr, None)
        if original is None or not callable(original):
            continue
        if getattr(original, "__tensorcost_wrapped__", False):
            continue
        setattr(
            models,
            attr,
            _wrap_method(
                original,
                operation=operation,
                transport=transport,
                tenant_id=tenant_id,
                environment=environment,
                connection_id=connection_id,
                token_extractor=extractor,
                is_streaming=is_streaming,
                customer=customer,
                feature=feature,
                agent_id=agent_id,
                workflow_id=workflow_id,
                application=application,
                tags=tags,
                client_ref=client,
                prompt_hashes=prompt_hashes,
            ),
        )
