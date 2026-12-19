"""Loop detectors.

Mode A (content): the model announces an action in short phrases and never emits
  the tool call ("Let me run it. Run. Executing. Run. ..."). Detected on short,
  normalized prose segments outside code fences.
Mode B (reasoning): circular reasoning. A plain verification spiral is NOT
  repetitive (96% unique lines on the real case) and is left to the budget; this
  detector only fires on a low unique-line ratio (0.36 on the real circular case).
Mode C (history): the same set of tool calls, with the same results, repeated
  in consecutive turns.
Backstop (any mode): a window of output that compresses extremely well is a
  loop whatever its shape (long sentences, unpunctuated runs, table rows, code).
  Calibrated 2026-11-24 with zlib over 4,000-char windows: 41/41 real loop
  outputs <= 0.055; real assistant texts (43 of >= 4K chars from the opencode DB)
  >= 0.325; legitimate repetitive structure (200 distinct table rows, 150
  numbered steps) 0.13-0.14.
"""
import collections
import hashlib
import json
import re
import zlib

_SEG_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_NORM = re.compile(r"[^\w\s]")


def _norm(seg):
    return " ".join(_NORM.sub(" ", seg.lower()).split())


class ContentLoopDetector:
    def __init__(self, cfg):
        self.window = cfg["content_window_segments"]
        self.modal = cfg["content_modal_count"]
        self.run = cfg["content_short_run"]
        self.short_words = cfg["content_short_words"]
        self.buf = ""            # text not yet split into complete segments
        self.segments = []       # (normalized, is_short) of complete prose segments
        self.in_fence = False
        self.run_unique = cfg["content_short_run_unique_ratio"]
        self.hits = 0
        self.fired = False

    def feed(self, text):
        """Feed content text; returns True once a loop is confirmed."""
        if self.fired:
            return True
        self.buf += text
        parts = _SEG_SPLIT.split(self.buf)
        self.buf = parts.pop()  # last part may be incomplete
        for p in parts:
            self._segment(p)
            if self.fired:
                break
        return self.fired

    def _segment(self, raw):
        s = raw.strip()
        if not s:
            return
        if s.startswith("```"):
            self.in_fence = not self.in_fence
            return
        if self.in_fence or s.startswith("|"):
            return  # code and table rows are not prose
        n = _norm(s)
        if not n or not re.search(r"[a-z]", n):
            return  # tables rules, bullets, numbers only
        self.segments.append((n, len(n.split()) <= self.short_words))
        if self._check():
            self.hits += 1
            if self.hits >= 2:
                self.fired = True
        else:
            self.hits = 0

    def _check(self):
        win = self.segments[-self.window:]
        shorts = [n for n, short in win if short]
        if shorts and collections.Counter(shorts).most_common(1)[0][1] >= self.modal:
            return True
        # a long run of short segments is a loop only if it keeps cycling through a
        # few phrases; a checklist or file list of short UNIQUE items is not
        run = []
        for n, short in reversed(win):
            if not short:
                break
            run.append(n)
        return len(run) >= self.run and len(set(run)) / len(run) < self.run_unique


class RepetitionBackstop:
    """Fires when the latest window of output compresses below `ratio`, on two
    consecutive checks. Shape-independent; catches what the phrase detector can't."""

    def __init__(self, cfg):
        self.window = cfg["backstop_window_chars"]
        self.step = cfg["backstop_step_chars"]
        self.ratio = cfg["backstop_ratio"]
        self.text = ""
        self.next_check = self.window
        self.hits = 0
        self.fired = False

    def feed(self, text):
        if self.fired:
            return True
        self.text += text
        while len(self.text) >= self.next_check:
            w = self.text[self.next_check - self.window:self.next_check].encode()
            self.next_check += self.step
            if len(zlib.compress(w, 6)) / len(w) < self.ratio:
                self.hits += 1
                if self.hits >= 2:
                    self.fired = True
                    return True
            else:
                self.hits = 0
        if len(self.text) > 2 * self.window:  # keep memory bounded
            cut = len(self.text) - 2 * self.window
            self.text = self.text[cut:]
            self.next_check -= cut
        return False


def _prose_lines(text):
    out, fence = [], False
    for raw in text.split("\n"):
        l = raw.strip()
        if l.startswith("```"):
            fence = not fence
            continue
        if fence or len(re.findall(r"[A-Za-z]", l)) < 3:
            continue  # code, braces, table rules, bare numbers
        out.append(l)
    return out


def reasoning_is_circular(text, cfg):
    lines = _prose_lines(text)
    n = cfg["reasoning_loop_lines"]
    if len(lines) < n:
        return False
    recent = lines[-n:]
    return len(set(recent)) / len(recent) < cfg["reasoning_loop_unique_ratio"]


# Client-side context managers rewrite history before sending it. cortexkit
# magic-context (an opencode plugin) prefixes every tool output with a unique
# "§N§ " tag, so identical results never hash equal unless the tag is stripped,
# and it replaces old outputs/inputs with "[dropped §N§]". A dropped turn's real
# content is unknown, so it must never count as a repeat.
_MC_TAG = re.compile(r"^(?:\s*§\d+§\s*)+")
_MC_DROPPED = re.compile(r"\[dropped §\d+§\]")


def _result_text(content):
    if isinstance(content, list):  # OpenAI content parts
        content = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    if not isinstance(content, str):
        content = json.dumps(content, sort_keys=True, ensure_ascii=False)
    return _MC_TAG.sub("", content)


def _turn_signature(calls, results_by_id, results_in_order):
    """Signature of one tool turn: each call paired with ITS result, order-insensitive.
    None when the content is unknowable (dropped by a context manager) or a call
    has no result to pair with."""
    pairs = []
    for k, tc in enumerate(calls):
        fn = tc.get("function") or {}
        args = fn.get("arguments")
        if isinstance(args, str):
            if _MC_DROPPED.search(args):
                return None
            try:
                args = json.loads(args)
            except ValueError:
                pass
        if tc.get("id") in results_by_id:
            res = results_by_id[tc.get("id")]
        elif k < len(results_in_order):
            res = results_in_order[k]
        else:
            return None
        text = _result_text(res)
        if _MC_DROPPED.fullmatch(text.strip()):
            return None
        pairs.append(json.dumps([fn.get("name"), args, hashlib.sha1(text.encode()).hexdigest()],
                                sort_keys=True, ensure_ascii=False))
    return json.dumps(sorted(pairs))


def repeated_tool_turns(messages, cfg):
    """If the history ENDS with >= threshold consecutive identical tool turns (same
    calls, each with the same result), return (count, tool_names); else None.
    Only consecutive repeats count: an edit -> test -> edit -> test cycle where the
    test output stays the same is not a loop."""
    turns = []
    i = 0
    while i < len(messages):
        m = messages[i]
        if m.get("role") == "user" or (m.get("role") == "assistant" and not m.get("tool_calls")):
            # a new user message (incl. opencode's synthetic ones) or a text answer ends
            # the run: repeats before it are not this turn's loop (seen 2026-11-24 17:35Z,
            # the note re-fired after the model had answered and opencode continued)
            turns = []
            i += 1
            continue
        if m.get("role") == "assistant" and m.get("tool_calls"):
            by_id, in_order = {}, []
            j = i + 1
            while j < len(messages) and messages[j].get("role") == "tool":
                in_order.append(messages[j].get("content"))
                if messages[j].get("tool_call_id") is not None:
                    by_id[messages[j]["tool_call_id"]] = messages[j].get("content")
                j += 1
            names = sorted({(tc.get("function") or {}).get("name") for tc in m["tool_calls"]})
            turns.append((_turn_signature(m["tool_calls"], by_id, in_order), names))
            i = j
        else:
            i += 1
    if not turns:
        return None
    last_sig, names = turns[-1]
    if last_sig is None:
        return None
    count = 0
    for sig, _ in reversed(turns[-cfg["repeat_window_turns"]:]):
        if sig != last_sig:
            break
        count += 1
    if count >= cfg["repeat_threshold"]:
        return count, names
    return None


# Think-tag leak (2026-11-24). The engine ends the reasoning phase at the first
# TEXT "</think>" in the stream (ChatSplitter: buffer_.find("</think>")), so when
# DS41 quotes the tag while thinking (e.g. reading code that contains it) the rest of
# its thinking arrives as content. The engine consumes the tag and trims the leading
# whitespace, so the content then starts by continuing the broken-off quote.
# Calibrated on 212 real reasoning->content transitions (22/22 leaks, 0/190 false); 351 transitions
# incl. live 0.3.0 runs after the "("/"?" fix: 42 leaks, 0 false.
_LEAD_TAG = re.compile(r"^\s*(?:§\d+§\s*)?")
_PARTIAL_TAG = re.compile(r"^\s*§\d*$")
# a quote/backtick at the start of the content is a cut quote only when it CLOSES something: then punctuation,
# brackets or quotes (if any), then a space or the end. "`egl-wayland` is installed" opens an inline-code span,
# a normal reply start (0.4.11, see continues_quote)
_CLOSE_RUN = re.compile(r"^[`\"'][.,;:!?)\]|`\"']*(?:\s|$)")
_TAGLIKE = re.compile(r"<\/?[A-Za-z_]")  # "<tool_call>", not an answer that opens with "<<Title>>"


def continues_quote(reasoning, text):
    """Whether `text`, right after a think split, continues a quote that the split
    broke off. True/False, or None while there is not enough text to decide."""
    if not text.strip() or _PARTIAL_TAG.match(text):
        return None
    h = _LEAD_TAG.sub("", text, count=1)
    if not h or (len(h) < 8 and "</think>".startswith(h)):
        return None  # empty, or a tag split across deltas
    if h.startswith("</think>") or h[0] in ")];,":
        return True  # a closing delimiter: the quote was cut
    if h[0] in "`\"'":
        # 0.4.11 (live 2026-12-19): 7 of 45 turns of one session started the reply `§N§ \`ident\` ...` and were
        # rerouted into the thinking as "</ think>". Only a closing run counts; a code fence counts if one is open
        if h.startswith("```"):
            return reasoning.count("```") % 2 == 1
        if len(h) < 3:
            return None  # a lone quote character: wait for the next characters
        return bool(_CLOSE_RUN.match(h))
    # weaker openers count only if the thinking broke off mid-sentence. "(" and "?"
    # added 2026-11-24 after two misses in live use: `...text after </think> (per
    # docstring)` and `...does it include </think>? In policy.py...`
    # "<" added 2026-11-29 (0.4.10): a title call quoted the four tags; the split came at the quoted
    # `</think>` and the rest of the thinking, starting `<tool_call> </tool_call>.`, went out as the answer
    if (h[0].islower() or h[0] in ".:=(?!" or _TAGLIKE.match(h)) and reasoning.rstrip()[-1:] not in ".!?":
        return True
    # a quoted format example, "<think>reasoning.</think>Text": the split came at the example's close, a
    # `<think>` is still open in the thinking just before it, and the text follows with no break
    # (live 2026-11-29: 11,118 characters of thinking went out as the answer)
    if _quoted_opener_open(reasoning) and not text[:1].isspace() and not text.startswith("§"):
        return True
    return False


def closes_thinking(before, after):
    """Inside leaked thinking, whether a `</think>` is the model's own close (True),
    another quote of the tag (False), or undecided (None). Calibrated on the 22 real
    leaks (157 tags): a close directly follows a sentence end ("... now.</think>")
    and starts a new block (blank line, the "§N§" reply tag, or a capital); a quote
    never directly follows ".!?"."""
    if not before.endswith((".", "!", "?")) or before.endswith(("..", "…")):
        return False  # no sentence end, or an ellipsis ("ends with `...</think>`")
    if not after:
        return None
    if after[0] in " \t\r\n§#*|-":
        return True
    if after[0].isupper() or after[0].isdigit():
        # a capital right after the tag, no break: a real close can look like that, but so does a
        # quoted format example ("<think>reasoning.</think>Text") whose `<think>` is still open
        # in the thinking just before it. Seen live 2026-11-29 (a leak classified closed at an
        # example, the rest of the thinking went out as the answer).
        return not _quoted_opener_open(before)
    return False


def _quoted_opener_open(before, window=400):
    """A quoted `<think>` in the last `window` characters of `before` with no closing
    tag (real or defused) after it."""
    # the harness plugin shows the model control strings with a zero-width space after the first
    # character, and the model copies that form into its thinking: look through it
    tail = before[-window:].replace("\u200b", "")
    i = tail.rfind("<think>")
    return i != -1 and tail.rfind("</think>") < i and tail.rfind("</ think>") < i


def reasoning_streak(messages, cap_chars, cfg):
    """Cross-turn thinking runaway (seen live 2026-11-25, guard 0.3.1): once a few turns
    think to the budget cap, every later turn rereads those capped blocks in its history
    (opencode sends reasoning back) and thinks to the cap again, and each turn then ends
    in the thinking-off fallback anyway. Returns {"capped": n, "of": m} when at least
    `streak_capped` of the last `streak_window` assistant turns WITH reasoning reached
    the cap, unless `streak_probe_after` reasoning-less turns already follow (then one
    turn may think again, as a probe). Else None.

    "Reached the cap" means a reasoning length between streak_cap_fraction and
    streak_cap_upper times `cap_chars`: a turn cut under a larger budget (longer
    reasoning) is not capped under the current one (2026-11-26 replay: max-effort
    history in a 4096-budget turn tripped the old one-sided check in 4 of 12 turns)."""
    lens, trailing_off = [], 0
    for m in messages:
        if m.get("role") != "assistant":
            continue
        r = m.get("reasoning_content") or m.get("reasoning") or ""
        if isinstance(r, str) and r.strip():
            lens.append(len(r))
            trailing_off = 0
        else:
            trailing_off += 1
    if trailing_off >= cfg["streak_probe_after"]:
        return None
    recent = lens[-cfg["streak_window"]:]
    lo, hi = cfg["streak_cap_fraction"] * cap_chars, cfg["streak_cap_upper"] * cap_chars
    capped = sum(1 for n in recent if lo <= n <= hi)
    if capped >= cfg["streak_capped"]:
        return {"capped": capped, "of": len(recent)}
    return None
