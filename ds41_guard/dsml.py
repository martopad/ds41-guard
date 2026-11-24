"""Parse DS41 raw output text (after </think>) into content + OpenAI tool calls.

Port of the engine's parse_tool_calls (src/serve/deepseek_chat.cpp, strix tree
02b7e3e0): a calls block starts at "\\n\\n<｜DSML｜ calls"; a malformed block
leaves the whole text as content.
"""
import json
import uuid

from .prompt import DSML

CALLS_START = "\n\n<" + DSML + " calls"
BLOCK_END = "</" + DSML + " calls>"
CALL_START = "<" + DSML + " invoke"
CALL_END = "</" + DSML + " invoke"
PARAM_START = "<" + DSML + " parameter"
PARAM_END = "/" + DSML + " parameter"


class _Malformed(Exception):
    pass


def _read_until(text, i, stops):
    best, hit = -1, None
    for s in stops:
        p = text.find(s, i)
        if p != -1 and (best == -1 or p < best):
            best, hit = p, s
    if hit is None:
        return None, text[i:], len(text)
    return hit, text[i:best], best + len(hit)


def _parse_block(text, i):
    calls = []
    while True:
        stop, before, i = _read_until(text, i, (CALL_START, BLOCK_END))
        if before != ">\n":
            raise _Malformed("tool call format")
        if stop == BLOCK_END:
            return calls
        if stop is None:
            raise _Malformed("tool call format")
        stop, before, i = _read_until(text, i, (PARAM_START, CALL_END))
        lead = len(before) - len(before.lstrip(" \t\r\n"))
        if not before[lead:].startswith('name="') or not before.endswith('">\n'):
            raise _Malformed("tool name format")
        name = before[lead + 6:len(before) - 3]
        args = {}
        while stop == PARAM_START:
            hit, param, i = _read_until(text, i, (PARAM_END,))
            if hit is None:
                raise _Malformed("parameter format")
            q1 = param.find('" string="')
            if not param.startswith(' name="') or q1 == -1 or not param.endswith("<"):
                raise _Malformed("parameter format")
            key = param[7:q1]
            rest = param[q1 + 10:]
            if rest.startswith('true">'):
                is_string, value = True, rest[6:-1]
            elif rest.startswith('false">'):
                is_string, value = False, rest[7:-1]
            else:
                raise _Malformed("parameter format")
            if key in args:
                raise _Malformed("duplicate parameter")
            if is_string:
                args[key] = value
            else:
                try:
                    args[key] = json.loads(value)
                except ValueError:
                    args[key] = value
            stop, before, i = _read_until(text, i, (PARAM_START, CALL_END))
            if before != ">\n":
                raise _Malformed("parameter format")
        calls.append({"name": name, "arguments": args})


def parse(text):
    """-> (content, tool_calls or None, ok). tool_calls are OpenAI-shaped dicts."""
    at = text.find(CALLS_START)
    if at == -1:
        return text, None, True
    try:
        calls = _parse_block(text, at + len(CALLS_START))
    except _Malformed:
        return text, None, False
    out = []
    for c in calls:
        out.append({"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                    "function": {"name": c["name"],
                                 "arguments": json.dumps(c["arguments"], ensure_ascii=False,
                                                         separators=(",", ":"))}})
    return text[:at], out, True


def safe_content_prefix(text):
    """Length of text that can be released as content while streaming: never release
    anything that could be the start of a calls block."""
    at = text.find(CALLS_START)
    if at != -1:
        return at
    # hold back a possible partial CALLS_START at the tail
    for k in range(min(len(CALLS_START) - 1, len(text)), 0, -1):
        if CALLS_START.startswith(text[-k:]):
            return len(text) - k
    return len(text)
