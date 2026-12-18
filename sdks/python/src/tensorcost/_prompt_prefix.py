"""Hashes of a prompt's opening, so TensorCost can estimate what prompt
caching would save.

Providers cache a request from its first byte up to a point, in the order
tools, system, messages. Two calls that share a long fixed opening and end
differently would hit the same cache entry. So each call gets up to three
hashes: of the first 4 KB, 16 KB and 64 KB of a canonical stream laid out in
that order. Only the hashes leave the process, never prompt text.

The rules are TensorCost's server-side ones, which are written in
JavaScript, copied exactly: the vector file in tests/fixtures is shared byte
for byte with the Node SDK and the server, and all three must produce the
same hashes for it. Python's ``json.dumps`` writes numbers differently from
``JSON.stringify``, so the serialiser here is written by hand.

SDK-only additions that change nothing the vectors pin:

* The stream is written only as far as the largest rung, and a long string
  only as far as it needs, so hashing a call costs little however large its
  prompt.
* Binary values (an image's bytes in a Bedrock Converse block) are written as
  the base64 string the provider receives on the wire.
* A pydantic model is read through ``model_dump(mode="json", by_alias=True,
  exclude_none=True)``. That is close to, not exactly, what its SDK sends:
  the provider SDKs dump with ``exclude_unset``, so a field set to None
  explicitly reaches the wire as null, while ``exclude_none`` leaves it out
  of the hash. A request built the same way always hashes the same. The
  provider SDKs' not-given sentinels are left out like a missing key. Any
  other object makes the body unreadable, and it gets no hashes.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import re
from collections.abc import Mapping
from typing import Any, Optional

#: Rung lengths in UTF-8 bytes of the canonical stream.
PREFIX_RUNG_BYTES = (4096, 16384, 65536)

#: The largest rung: the stream is never written past it.
_LARGEST_RUNG = PREFIX_RUNG_BYTES[-1]

#: An InvokeModel body above this is not parsed for hashing.
MAX_PARSED_BODY_BYTES = 1024 * 1024

#: Keys that mark a cache point. Dropped so turning caching on keeps the hashes.
_CACHE_MARKERS = frozenset({"cache_control", "cachePoint"})

#: JavaScript numbers hold integers exactly up to here.
_MAX_EXACT_INT = 2**53

_SURROGATE = re.compile("[\ud800-\udfff]")

#: The provider SDKs' "argument not given" sentinels (openai, anthropic).
_SENTINELS = frozenset({"NotGiven", "Omit"})


class _Unreadable(Exception):
    """The body holds something this can't write the way the server would."""


class _Enough(Exception):
    """The writer holds enough of the stream."""


def _is_sentinel(v: Any) -> bool:
    return type(v).__name__ in _SENTINELS


def _plain(v: Any) -> Any:
    """A pydantic model as its JSON dict; anything else unchanged."""
    dump = getattr(v, "model_dump", None)
    if dump is None or isinstance(v, (Mapping, list, tuple, str, bytes)):
        return v
    try:
        return dump(mode="json", by_alias=True, exclude_none=True)
    except TypeError:
        return dump(mode="json", exclude_none=True)


class _Writer:
    """Collects the stream. ``limit`` counts code points, and every code point
    is at least one UTF-8 byte, so once the writer holds ``limit`` code points
    it holds at least ``limit`` bytes."""

    def __init__(self, limit: float) -> None:
        self.parts: list[str] = []
        self.size = 0
        self.limit = limit

    def push(self, s: str) -> None:
        self.parts.append(s)
        self.size += len(s)
        if self.size >= self.limit:
            raise _Enough

    def room(self) -> float:
        return self.limit - self.size


def _js_string(s: str) -> str:
    """``JSON.stringify(s)``: the same escapes as ``json.dumps`` without
    ensure_ascii, plus lone surrogates written as ``\\udxxx``."""
    out = json.dumps(s, ensure_ascii=False)
    return _SURROGATE.sub(lambda m: "\\u%04x" % ord(m.group()), out)


def _js_number(x: Any) -> str:
    """``JSON.stringify(x)`` for a number: shortest round-trip digits, laid out
    by the rules of ECMAScript's Number::toString."""
    if isinstance(x, int):
        if abs(x) <= _MAX_EXACT_INT:
            return str(int(x))
        try:
            x = float(x)
        except OverflowError:
            return "null"
    x = float(x)
    if math.isnan(x) or math.isinf(x):
        return "null"
    if x == 0:
        return "0"
    sign = "-" if x < 0 else ""
    mantissa, _, exp = repr(abs(x)).partition("e")
    whole, _, frac = mantissa.partition(".")
    digits = whole + frac
    n = len(whole) + (int(exp) if exp else 0)
    stripped = digits.lstrip("0")
    n -= len(digits) - len(stripped)
    digits = stripped.rstrip("0")
    k = len(digits)
    if k <= n <= 21:
        return sign + digits + "0" * (n - k)
    if 0 < n <= 21:
        return sign + digits[:n] + "." + digits[n:]
    if -6 < n <= 0:
        return sign + "0." + "0" * (-n) + digits
    e = n - 1
    exp_str = ("+" if e >= 0 else "-") + str(abs(e))
    if k == 1:
        return sign + digits + "e" + exp_str
    return sign + digits[0] + "." + digits[1:] + "e" + exp_str


def _clip(s: str, room: float) -> str:
    """A string cut a little past the room left; escaping only lengthens it,
    so the cut copy still fills the room."""
    if math.isinf(room) or len(s) <= room + 1:
        return s
    return s[: int(room) + 1]


def _base64(v: Any, room: float) -> str:
    view = memoryview(v).cast("B")
    if not math.isinf(room):
        # 3 bytes become 4 characters, so this many bytes fill the room left.
        view = view[: 3 * math.ceil(max(room, 0) / 4)]
    return base64.b64encode(view).decode("ascii")


def _only_markers(v: Any) -> bool:
    """An object with keys, every one of them a cache marker: dropped from its array."""
    v = _plain(v)
    return isinstance(v, Mapping) and len(v) > 0 and all(k in _CACHE_MARKERS for k in v)


def _write(v: Any, w: _Writer) -> None:
    """Compact JSON as the server writes it: object keys sorted by code point
    (UTF-8 byte order), cache markers left out, an array element of cache
    markers only left out, strings and numbers as ``JSON.stringify`` writes
    them."""
    v = _plain(v)
    if v is None:
        w.push("null")
    elif isinstance(v, bool):
        w.push("true" if v else "false")
    elif isinstance(v, str):
        w.push(_js_string(_clip(v, w.room())))
    elif isinstance(v, (int, float)):
        w.push(_js_number(v))
    elif isinstance(v, (bytes, bytearray, memoryview)):
        w.push('"')
        w.push(_base64(v, w.room()))
        w.push('"')
    elif isinstance(v, (list, tuple)):
        w.push("[")
        first = True
        for e in v:
            if _only_markers(e):
                continue
            if not first:
                w.push(",")
            first = False
            if _is_sentinel(e):
                w.push("null")
            else:
                _write(e, w)
        w.push("]")
    elif isinstance(v, Mapping):
        if not all(isinstance(k, str) for k in v):
            raise _Unreadable
        keys = sorted(k for k in v if k not in _CACHE_MARKERS and not _is_sentinel(v[k]))
        w.push("{")
        for i, k in enumerate(keys):
            w.push(("," if i else "") + _js_string(k) + ":")
            _write(v[k], w)
        w.push("}")
    else:
        raise _Unreadable


def _present(v: Any) -> bool:
    return v is not None and not _is_sentinel(v)


def _prompt_pieces(body: Any) -> Optional[list]:
    """The pieces in the order providers cache them; None when the body has none."""
    body = _plain(body)
    if not isinstance(body, Mapping):
        return None
    pieces: list = []
    tool_config = _plain(body.get("toolConfig"))
    tools = body.get("tools")
    if not _present(tools) and isinstance(tool_config, Mapping):
        tools = tool_config.get("tools")
    if _present(tools):
        pieces.append(tools)
    system = body.get("system") if _present(body.get("system")) else body.get("instructions")
    if _present(system):
        pieces.append(system)
    messages = body.get("messages") if _present(body.get("messages")) else body.get("input")
    if _present(messages):
        pieces.append(messages)
    if isinstance(body.get("prompt"), str):
        pieces.append(body["prompt"])
    if isinstance(body.get("inputText"), str):
        pieces.append(body["inputText"])
    return pieces or None


def _stream(body: Any, limit: float) -> Optional[str]:
    pieces = _prompt_pieces(body)
    if pieces is None:
        return None
    w = _Writer(limit)
    try:
        for i, piece in enumerate(pieces):
            if i:
                w.push("\n")
            _write(piece, w)
    except _Enough:
        pass
    return "".join(w.parts)


def canonical_prompt_stream(body: Any) -> Optional[str]:
    """The prompt as one string: tools, system, messages, then legacy
    ``prompt`` and Titan ``inputText``. None when the body has none of them.
    Whole, for tests; the hashes read only as much as they need. Raises on a
    body it can't read."""
    return _stream(body, math.inf)


def prompt_prefix_hashes(body: Any) -> Optional[list[str]]:
    """sha256 of the stream's first 4 KB, 16 KB and 64 KB (bytes), for each
    rung the stream reaches, shortest first. Empty when the prompt is too
    short to cache. None when the body has no prompt, or holds something this
    can't read: this never raises."""
    try:
        stream = _stream(body, _LARGEST_RUNG)
        if stream is None:
            return None
        data = stream.encode("utf-8")
        return [hashlib.sha256(data[:rung]).hexdigest() for rung in PREFIX_RUNG_BYTES if len(data) >= rung]
    except Exception:  # noqa: BLE001 - hashing never breaks a call (RecursionError included)
        return None


def prefix_hashes_field(hashes: Optional[list[str]]) -> dict:
    """The observation's ``prompt_prefix_hashes``, absent when there is nothing to say."""
    return {"prompt_prefix_hashes": hashes} if isinstance(hashes, list) else {}


def invoke_model_body(raw: Any) -> Any:
    """An InvokeModel request body, parsed. It reaches the SDK as a JSON string
    or its bytes; anything else (a file object), or anything over 1 MB, is
    None."""
    try:
        if isinstance(raw, str):
            if len(raw) > MAX_PARSED_BODY_BYTES:
                return None
            return json.loads(raw)
        if isinstance(raw, (bytes, bytearray, memoryview)):
            if len(raw) > MAX_PARSED_BODY_BYTES:
                return None
            return json.loads(bytes(raw).decode("utf-8"))
        return None
    except Exception:  # noqa: BLE001
        return None


def vertex_request_body(params: Any) -> Optional[dict]:
    """A Vertex generate_content request laid out as the stream reads it: the
    config's tools, its system instruction as ``system``, and ``contents`` as
    ``messages``. None when the request isn't a mapping."""
    try:
        params = _plain(params)
        if not isinstance(params, Mapping):
            return None
        config = _plain(params.get("config"))
        if not isinstance(config, Mapping):
            config = {}

        def first(*values: Any) -> Any:
            return next((v for v in values if _present(v)), None)

        tools = first(config.get("tools"), params.get("tools"))
        system = first(
            config.get("systemInstruction"), config.get("system_instruction"),
            params.get("systemInstruction"), params.get("system_instruction"),
        )
        body: dict = {}
        if tools is not None:
            body["tools"] = tools
        if system is not None:
            body["system"] = system
        if _present(params.get("contents")):
            body["messages"] = params["contents"]
        return body
    except Exception:  # noqa: BLE001
        return None
