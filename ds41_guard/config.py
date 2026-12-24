"""Guard configuration: built-in defaults, optionally overridden by a JSON file."""
import json
import os

DEFAULTS = {
    "listen_host": "127.0.0.1",
    "listen_port": 5900,
    "upstream": "http://127.0.0.1:5899",  # the deployed value comes from ds41_guard_upstream
    "upstream_timeout_s": 1800,
    "log_dir": os.path.expanduser("~/ds41-guard/logs"),
    "log_retention_days": 14,
    "log_max_capture_mb": 2048,
    # Mode B: reasoning budget, in estimated tokens (chars / chars_per_token).
    # 3.5 chars/token measured on a real DS41 runaway (28,420 chars = 8,192 tokens).
    "chars_per_token": 3.5,
    "budget_by_effort": {"low": 1536, "medium": 4096, "high": 6144, "xhigh": 8192, "max": 8192},
    "budget_default": 6144,          # thinking on, no effort given
    "min_continuation_tokens": 1024,
    # Cross-turn runaway (detect.reasoning_streak): when 2 of the last 3 thinking turns
    # in the history hit the cap, run this turn thinking-off straight away (the same
    # request the per-turn fallback would send), probing again after 3 such turns
    "streak_window": 3,
    "streak_capped": 2,
    "streak_cap_fraction": 0.95,
    # ... and at most this multiple of the cap: a budget cut lands at 1.000-1.001x the
    # cap (2,018 logged turns), so a longer reasoning was cut under a LARGER budget
    # (e.g. history from max effort in a medium turn) and does not count as capped
    "streak_cap_upper": 1.10,
    "streak_probe_after": 3,
    # Mode B early trigger: circular reasoning (unique-line ratio over recent lines)
    "reasoning_loop_lines": 40,
    "reasoning_loop_unique_ratio": 0.5,
    # Mode A: content loop detector
    "content_window_segments": 48,
    "content_modal_count": 8,
    "content_short_run": 16,
    "content_short_words": 5,
    # the short-run rule fires only if the run cycles through few phrases
    # (unique/total below this); a list of short unique items is not a loop
    "content_short_run_unique_ratio": 0.5,
    # Backstop for any output shape (see detect.RepetitionBackstop): zlib ratio of
    # the last window, checked every step, confirmed twice
    "backstop_window_chars": 4000,
    "backstop_step_chars": 1000,
    "backstop_ratio": 0.08,
    # content is released to the client with this lag so a loop can be cut before
    # it reaches opencode (real loops fired at 581-1071 chars of content)
    "content_holdback_chars": 800,
    # Recovery
    "max_retries": 2,
    "nudge_text": ("Stop announcing what you will do. Make the next tool call now, "
                   "using the tool-call format, with no text before it."),
    # requests without tools (or tool_choice "none"): no tool-call ladder
    "nudge_text_no_tools": ("Stop repeating yourself. Give your complete answer now, "
                            "concisely, without restating earlier text."),
    # Empty answer (2 of 2,974 logged turns, both agent turns at max effort: the thinking
    # announced the next step, e.g. "Let's run.", then the turn stopped with no text and
    # no tool call). Retried through the same ladder as a content loop, with these notes.
    "empty_answer_retry": True,
    "empty_nudge_text": ("Note from the serving layer: your previous attempt at this reply ended "
                         "without a tool call or an answer. Continue now: if a tool call is the next "
                         "step, make it, using the tool-call format; otherwise give your answer."),
    "empty_nudge_text_no_tools": ("Note from the serving layer: your previous attempt at this reply "
                                  "ended without an answer. Give your complete answer now."),
    # Mode B cut: optional sentence appended to the cut thinking before it is closed, so
    # the model answers instead of thinking on in the answer (GPQA 2026-11-26: 4 of 24
    # cuts at 4096 kept reasoning as visible content, 87K-226K chars). off | no_tools |
    # always; a request may override it with a top-level "cut_transition" field.
    "cut_transition": "off",
    "cut_transition_text": ("Considering the limited time, I have to give the answer now, "
                            "based on the thinking so far."),
    # A turn answered with thinking off sees none of the model's earlier thinking: the engine then leaves all of it out of
    # the prompt. So the latest thinking goes along as a closing system message ({thinking}); "" turns that off.
    # cut_thoughts_text: this turn's own thinking, cut, where a token-ID continuation is impossible (image requests).
    # off_thoughts_text: the streak breaker; that thinking is from an earlier turn and may already have been acted on.
    "cut_thoughts_text": ("Your thinking for this step was stopped before you could act on it. This is what you had thought so "
                          "far; it is your own work and nobody else has seen it:\n\n<unfinished_thinking>\n{thinking}\n"
                          "</unfinished_thinking>\n\nContinue from there: take the step it was leading to now. Do not start over."),
    "off_thoughts_text": ("You answer this step without thinking first. Your thinking of the earlier steps is not shown above, so "
                          "here is the latest of it. It is your own work and nobody else has seen it; it may break off in the "
                          "middle:\n\n<latest_thinking>\n{thinking}\n</latest_thinking>\n\nThe conversation above shows what you "
                          "have done since then. Go on from there: if what this thinking was leading to is still open, do it now; "
                          "if it is done, do not do it again."),
    # the engine's cap when a request sets neither max_completion_tokens nor max_tokens
    # (the strix_ds41 launchers pass --default-max-tokens 1024; engines from 9aab39ac
    # default to 16384 without the flag, so keep this equal to strix_ds41_default_max_tokens)
    "default_max_tokens": 1024,
    # Mode C: repeated identical tool turns in the incoming history
    "repeat_window_turns": 8,
    "repeat_threshold": 3,
    # after this many more identical repeats (notes already sent), answer without tools
    "repeat_escalate_after": 2,
    # guard-side SSE keepalive while it holds text back in a completions continuation
    "guard_keepalive_s": 10,
    # sampling for requests that set none (e.g. {"temperature": 1.0, "top_p": 1.0},
    # DeepSeek's recommendation); empty = greedy, as the engine does by default
    "default_sampling": {},
    # a sampled request seen again within this window (a client retry) gets seed = repeat count
    "retry_window_s": 600,
    # Engine self check: /tokenize must agree with chat prompt_tokens (needed for
    # the token-ID continuations); re-run when /v1/models capabilities_id changes
    "engine_check_interval_s": 30,
}


def load(path=None):
    cfg = json.loads(json.dumps(DEFAULTS))
    path = path or os.environ.get("DS41_GUARD_CONFIG")
    if path and os.path.exists(path):
        with open(path) as f:
            user = json.load(f)
        for k, v in user.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    return cfg
