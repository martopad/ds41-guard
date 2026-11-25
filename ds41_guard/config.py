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
    # the engine's cap when a request sets neither max_completion_tokens nor max_tokens
    # (strix-deepseek41-serve default_max_tokens = 1024; no --default-max-tokens flag set)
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
