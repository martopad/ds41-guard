"""Continuation prompts built from the engine's own tokens.

The engine renders chat requests itself. `/tokenize` with a chat body goes through
the same `chat_prompt()` as `/v1/chat/completions` (api.cpp, tree 02b7e3e0): the
`tool_choice: "none"` hint, top-level kwargs, the `reasoning` alias and
`preserve_thinking` all included. `/v1/completions` accepts a token-ID array as
its prompt. A continuation is therefore

    tokenize(chat request) + tokenize(text the guard appends)

exact by construction, with no local template. Text tokenization adds no BOS.
Verified live: chat `/tokenize` 31 = chat `prompt_tokens` 31, and `"\\n\\n</think>"`
encodes to [271, 128822] (`</think>` is the special token).

The one thing the guard cannot reproduce exactly is generated text that itself
contains special-token text (e.g. the model quoting `<｜DSML｜ ...>`): re-encoding
it would turn those characters into real special tokens. `special_text()` flags
that case so the caller can fall back.
"""
import re

END_THINK = "</think>"
# how a QUOTED think tag is written back into reasoning: re-encoding the literal text
# would produce the real end-of-thinking token (in a continuation prompt, or when the
# client sends the reasoning back in history)
ESCAPED_END_THINK = "</ think>"
DSML = "｜DSML｜"
CALLS_OPEN = "<" + DSML + " calls>"

_SPECIAL_TEXT = re.compile(r"</?｜")


def has_media(req):
    """True when a chat request carries image (or other media) content parts. The engine's rendered prompt then
    holds virtual ids for the media rows: /tokenize lists them, /v1/completions cannot take them, so a
    token-ID continuation of such a request is impossible."""
    for m in req.get("messages") or []:
        content = m.get("content") if isinstance(m, dict) else None
        if isinstance(content, list):
            for p in content:
                if isinstance(p, dict) and (p.get("type") in ("image_url", "image", "input_image", "video_url")
                                            or "image_url" in p or "image" in p):
                    return True
    return False


def special_text(text):
    return bool(text) and _SPECIAL_TEXT.search(text) is not None


def thinking_settings(body):
    """(thinking_on, effort_label) as the engine reads the request.

    Mirrors render_chat_prompt(): each key is read from chat_template_kwargs first,
    then from the request body; enable_thinking counts only as a bool (the serve's
    default_thinking is false: the launchers pass --default-thinking off, which
    engines from 9aab39ac need, as their default is on); reasoning_effort counts
    only as a string, with
    "minimal" -> "low" and "none" -> thinking off. An integer effort is ignored.
    """
    kw = body.get("chat_template_kwargs")
    kw = kw if isinstance(kw, dict) else {}

    def kwarg(key):
        return kw[key] if key in kw else body.get(key)

    on = kwarg("enable_thinking")
    on = on if isinstance(on, bool) else False
    effort = kwarg("reasoning_effort")
    label = None
    if isinstance(effort, str):
        effort = "low" if effort == "minimal" else effort
        if effort == "none":
            on = False
        else:
            label = effort
    return on, label


def chat_body_for_tokenize(req):
    """The chat request as /tokenize should see it (generation fields removed)."""
    drop = {"stream", "stream_options", "max_tokens", "max_completion_tokens", "n", "stop",
            "temperature", "top_p", "top_k", "min_p", "seed", "logprobs", "top_logprobs"}
    return {k: v for k, v in req.items() if k not in drop}


def escape_think_tags(text):
    """Generated text with literal think tags defused, for re-encoding."""
    return text.replace("</think>", ESCAPED_END_THINK).replace("<think>", "< think>")
