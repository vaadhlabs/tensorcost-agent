"""What one call of an agent's run was about, as a hash, so TensorCost can
notice a run that keeps making the same call without seeing any of its text.

Read from the call: what the agent was just told (a message, a tool result)
and the tool calls it had made to be told that, or its words when it made
none. In a tool's answer, ids, numbers and times become "#", since a retry's
answer differs from the first by exactly those. Everything else is read as it
was written, and nothing is left out: text past ``_FLATTEN_MAX`` is read
without flattening, and a call with more parts than ``_MAX_NODES`` gets no
fingerprint. The hash is salted with the run's id, so the same prompt in two
runs gives two hashes, and starts with the version of these rules.

A copy of TensorCost's server-side function, which is written in JavaScript;
the Node SDK has one too. The vector file in tests/fixtures is shared byte for
byte by all three, and each must match every one. Pydantic models are read as
``_prompt_prefix`` reads them.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from typing import Any, Optional

from ._prompt_prefix import _is_sentinel, _js_number, _plain

#: The version of the rules below, at the front of every fingerprint.
_VERSION = 1
#: Characters flattened in one call. Flattening is the slow part.
_FLATTEN_MAX = 65_536
#: Values and keys read in one call, and how deep they may nest.
_MAX_NODES = 10_000
_MAX_DEPTH = 100

_END = "\x1f"
_KEY = "\x1e"

#: Keys that differ on every call, or say nothing about it.
_SKIP_KEYS = frozenset({
    "cache_control", "cachePoint", "id", "call_id", "tool_call_id", "tool_use_id", "toolUseId",
    "signature", "thoughtSignature", "thought_signature",
})
#: Where a tool call keeps what it was asked to do. An "id" in there is the work, not a label.
_ARGUMENT_KEYS = frozenset({"input", "args", "arguments", "action"})
#: The model thinking aloud, worded differently each time round a loop.
_THINKING = frozenset({"thinking", "redacted_thinking", "reasoning"})
#: Chat roles that set the scene and are the same on every call.
_SETUP_ROLES = ("system", "developer")

_UUID = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
_WORD = re.compile(r"[A-Za-z0-9_]+")
_DIGIT = re.compile(r"[0-9]")
_JOINED = re.compile(r"#(?:[.,:+/-]#)+")
_SPACE = re.compile(r"[ \t\r\n]+")
_SURROGATE = re.compile("[\ud800-\udfff]")


class _TooMuch(Exception):
    """The call has more parts than are ever read."""


def _is_thinking(v: Any) -> bool:
    return isinstance(v, Mapping) and isinstance(v.get("type"), str) and v["type"] in _THINKING


def _flatten(s: str) -> str:
    """The text with every id, number and time as "#", and runs of space as one."""
    s = _UUID.sub("#", s)
    s = _WORD.sub(lambda m: "#" if _DIGIT.search(m.group()) else m.group(), s)
    s = _JOINED.sub("#", s)
    return _SPACE.sub(" ", s).strip(" ")


def _is_answer(v: Mapping) -> bool:
    """One tool's answer: a whole message, or one block of a message that may hold a person's words too."""
    if v.get("role") in ("tool", "function"):
        return True
    kind = v.get("type")
    if isinstance(kind, str) and kind.endswith(("tool_result", "_call_output")):
        return True
    return any(isinstance(_plain(v.get(k)), Mapping) for k in ("toolResult", "functionResponse", "function_response"))


class _Writer:
    def __init__(self) -> None:
        self.parts: list[str] = []
        self._to_flatten = _FLATTEN_MAX
        self._nodes = 0

    def _count(self, n: int, depth: int) -> None:
        self._nodes += n
        if self._nodes > _MAX_NODES or depth > _MAX_DEPTH:
            raise _TooMuch

    def write(self, v: Any, mode: str, ids: bool = False, depth: int = 0) -> None:
        """``mode`` is "asis", "flat", or "answers" (flat only inside a tool's answer).

        ``ids`` when the labels in ``_SKIP_KEYS`` are to be read too.
        """
        self._count(1, depth)
        v = _plain(v)
        if mode == "answers" and isinstance(v, Mapping) and _is_answer(v):
            mode = "flat"
        flat = mode == "flat"
        if isinstance(v, str):
            if flat:
                head = v[: self._to_flatten]
                self._to_flatten -= len(head)
                self.parts += (_flatten(head), v[len(head) :], _END)
            else:
                self.parts += (v, _END)
        elif isinstance(v, bool):
            self.parts += ("true" if v else "false", _END)
        elif isinstance(v, (int, float)):
            self.parts += ("#" if flat else _js_number(v), _END)
        elif isinstance(v, (bytes, bytearray, memoryview)):
            self.parts += ("~", hashlib.sha256(v).hexdigest(), _END)
        elif isinstance(v, (list, tuple)):
            self._count(len(v), depth)
            self.parts.append("[")
            for e in v:
                e = _plain(e)
                if not _is_thinking(e):
                    self.write(e, mode, ids, depth + 1)
            self.parts.append("]")
        elif isinstance(v, Mapping):
            self._count(len(v), depth)
            self.parts.append("{")
            # Python orders strings by code point, which is UTF-8 byte order.
            for k in sorted(k for k in v if isinstance(k, str) and (ids or k not in _SKIP_KEYS)):
                if v[k] is None or _is_sentinel(v[k]):
                    continue
                self.parts += (k, _KEY)
                self.write(v[k], mode, ids or (not flat and k in _ARGUMENT_KEYS), depth + 1)
            self.parts.append("}")
        else:
            self.parts += ("~", _END)


def _items_of(body: Any) -> Optional[list]:
    """The conversation, in whichever field this provider keeps it."""
    body = _plain(body)
    if not isinstance(body, Mapping):
        return None
    for key in ("messages", "input", "contents", "prompt", "inputText"):
        v = _plain(body.get(key))
        if isinstance(v, (str, Mapping)):
            return [v]
        if isinstance(v, (list, tuple)):
            return [_plain(i) for i in v]
    return None


def _made_by_model(item: Any) -> bool:
    if not isinstance(item, Mapping):
        return False
    if item.get("role") in ("assistant", "model"):
        return True
    kind = item.get("type")
    return isinstance(kind, str) and (kind == "reasoning" or kind.endswith("_call"))


def _calls_in(item: Any) -> list:
    """The tool calls in one item the model made."""
    if not isinstance(item, Mapping):
        return []
    if isinstance(item.get("type"), str) and item["type"].endswith("_call"):
        return [item]
    out: list = []
    if isinstance(item.get("tool_calls"), (list, tuple)):
        out += item["tool_calls"]
    if isinstance(_plain(item.get("function_call")), Mapping):
        out.append(item["function_call"])
    for blocks in (item.get("content"), item.get("parts")):
        if not isinstance(blocks, (list, tuple)):
            continue
        for b in map(_plain, blocks):
            if isinstance(b, Mapping) and (
                b.get("type") == "tool_use"
                or any(isinstance(_plain(b.get(k)), Mapping) for k in ("toolUse", "functionCall", "function_call"))
            ):
                out.append(b)
    return out


def _loop_text(body: Any) -> Optional[str]:
    items = _items_of(body)
    if items is None:
        return None
    start = len(items)
    while start > 0 and not _made_by_model(items[start - 1]):
        start -= 1
    first = start
    while first > 0 and _made_by_model(items[first - 1]):
        first -= 1
    told = [i for i in items[start:] if not (isinstance(i, Mapping) and i.get("role") in _SETUP_ROLES)]
    made = items[first:start]
    if not told and not made:
        return None
    calls = [c for i in made for c in _calls_in(i)]
    w = _Writer()
    # An answer is flattened only when the call it answers is here to tell it apart.
    w.write(told, "answers" if calls else "asis")
    w.write(calls or made, "asis")
    return "".join(w.parts)


def loop_fingerprint(workflow_id: str, model: str, body: Any) -> Optional[str]:
    """The call's fingerprint, a version and 32 hex characters. None when it has none: this never raises."""
    try:
        text = _loop_text(body)
        if text is None:
            return None
        # JavaScript writes half of a surrogate pair as U+FFFD.
        whole = _SURROGATE.sub("\ufffd", f"{workflow_id}\n{model}\n{text}")
        return f"{_VERSION}:{hashlib.sha256(whole.encode('utf-8')).hexdigest()[:32]}"
    except Exception:  # noqa: BLE001 - hashing never breaks a call (RecursionError included)
        return None


def loop_fingerprint_field(fingerprint: Optional[str]) -> dict:
    """The observation's ``loop_fingerprint``, absent when there is nothing to say."""
    return {"loop_fingerprint": fingerprint} if fingerprint else {}
