"""One guarded chat turn: stream from the engine, detect loops, recover.

Yields events for the server to serialize:
  ("reasoning", str) ("content", str) ("tool_calls", [call, ...])
  ("comment", str)   keepalive/comment lines to forward
  ("finish", reason)
Raises UpstreamError for engine errors (HTTP errors, error events in the stream,
a stream that ends without a finish); the server ends the client's turn cleanly.
State useful for logging is kept on the Turn object (interventions, receipts, usage).

Thinking is decided per attempt, never assumed from the original request: a
recovery attempt may run with thinking off, and whenever reasoning streams the
budget and the circular check apply to it.
"""
import copy
import json
import time

from . import detect, dsml
from .prompt import (CALLS_OPEN, END_THINK, ESCAPED_END_THINK, chat_body_for_tokenize, escape_think_tags, has_media,
                     special_text, thinking_settings)
from .upstream import UpstreamError

R3_MESSAGE = ("[ds41-guard] Generation stopped: the model kept repeating itself and "
              "did not recover after retries. Continue from the last completed step.")
R3_EMPTY = ("[ds41-guard] The model ended this turn without an answer or a tool call, "
            "even after retries. Continue from the last completed step.")
CUT_TRANSITIONS = ("off", "no_tools", "always")
MODE_C_NOTE = ("Note from the serving layer: your last {n} tool-call turns in a row were "
               "identical ({tools}) and returned identical results. Repeating them will not "
               "give new information. Use the results you already have: either take a "
               "different action or give your final answer now.")
MODE_C_FINAL = ("Note from the serving layer: your last {n} tool-call turns in a row were "
                "identical ({tools}) and returned identical results, even after an earlier note. "
                "Tool calls are disabled for this turn. Give your final answer now from the "
                "results you already have, and say what is still unresolved.")


def _release_point(text, released, limit, lag):
    """Release held content up to the last line break before `limit`, so a cut loop
    never leaves a half sentence in the client's transcript. A long line with no
    break (a long paragraph or code line) is released at a space once more than two
    lags are held, so streaming never stalls on it."""
    if limit <= released:
        return released
    nl = text.rfind("\n", released, limit)
    if nl != -1:
        return nl + 1
    if limit - released > lag:
        sp = text.rfind(" ", released, limit)
        if sp != -1:
            return sp + 1
    return released


SAMPLING_KEYS = ("temperature", "top_p", "top_k", "min_p", "seed")


def sampling_params(req):
    """The request's sampling settings (the engine samples since pin db589bf6)."""
    return {k: req[k] for k in SAMPLING_KEYS if req.get(k) is not None}


def _with_system(req, text):
    out = copy.deepcopy(req)
    out["messages"] = list(out.get("messages") or []) + [{"role": "system", "content": text}]
    return out


def _with_thinking_off(req):
    out = copy.deepcopy(req)
    kw = dict(out.get("chat_template_kwargs") or {})
    kw["enable_thinking"] = False  # chat_template_kwargs takes precedence over top-level
    out["chat_template_kwargs"] = kw
    return out


def _with_thoughts(req, reasoning, text):
    """The request plus the model's own thinking as a closing system message (`text` holds {thinking})."""
    if not text or not reasoning.strip():
        return req
    return _with_system(req, text.replace("{thinking}", escape_think_tags(reasoning)))


def _last_reasoning(req):
    for m in reversed(req.get("messages") or []):
        r = (m.get("reasoning_content") or m.get("reasoning")) if m.get("role") == "assistant" else None
        if isinstance(r, str) and r.strip():
            return r
    return ""


class Turn:
    def __init__(self, body, cfg, upstream, engine_ok, retry_index=0):
        self.cfg = cfg
        self.up = upstream
        self.engine_ok = engine_ok
        self.interventions = []
        self.receipts = []
        self.strix = None        # the engine's last full strix receipt (forwarded as-is)
        self.usage = None
        self.meta = {"id": None, "created": int(time.time()), "model": body.get("model")}
        self.current = None
        self.finish = None
        self.attempts = 0
        # set once the engine has accepted the request: from then on any failure ends
        # the turn cleanly (a client retry of the same request would just repeat it)
        self.upstream_started = False
        # everything the engine generated for this turn, over all attempts (chars); a
        # retry may only use what is left of the client's max tokens
        self.spent_chars = 0
        # one record per engine call (wall, time to first token, generated chars), so a
        # cut attempt that never got its engine receipt still shows prefill vs decode
        self.attempt_log = []
        self._first = None
        self._receipt_stream = None
        self.tool_args_chars = 0     # parsed tool-call argument text delivered this turn

        req = copy.deepcopy(body)
        bo = req.pop("thinking_budget", None)
        self.budget_override = bo if isinstance(bo, int) and not isinstance(bo, bool) and bo > 0 else None
        ct = req.pop("cut_transition", None)
        self.cut_transition = ct if ct in CUT_TRANSITIONS else cfg.get("cut_transition", "off")
        req["stream"] = True
        # guard-side sampling default (config default_sampling, off when empty): fills a
        # request that sets none of the sampling keys; explicit client settings win
        dflt = cfg.get("default_sampling") or {}
        if dflt and not sampling_params(req):
            req.update({k: v for k, v in dflt.items() if k in SAMPLING_KEYS})
        # seed policy (after the default, so a seed never turns sampling off): a sampled
        # request without a seed gets seed = how often this same request was seen in the
        # last minutes (0 the first time: reproducible), so a client's retry of a failed
        # turn draws differently instead of replaying the same tokens
        temp = req.get("temperature")
        if isinstance(temp, (int, float)) and not isinstance(temp, bool) and temp > 0 and "seed" not in req:
            req["seed"] = int(retry_index)
        # always ask the engine for usage (logged); the server forwards the usage
        # chunk to the client only if the client asked for it
        req["stream_options"] = dict(req.get("stream_options") or {}, include_usage=True)
        self.req = req
        self.thinking, self.effort_label = thinking_settings(req)
        self.budget = self._budget_for(req)
        self.has_tools = bool(req.get("tools")) and req.get("tool_choice") != "none"

    # ---------- helpers ----------
    def _budget_for(self, req):
        """Reasoning budget for an attempt. Applies whenever reasoning streams: if the
        request does not look like thinking (unknown shape) the default is used."""
        if self.budget_override:
            return self.budget_override
        on, label = thinking_settings(req)
        by = self.cfg["budget_by_effort"]
        if on and label in by:
            return by[label]
        return self.cfg["budget_default"]

    def _est_tokens(self, text):
        return len(text) / self.cfg["chars_per_token"]

    def _receipt(self, ev, kind):
        if ev.get("id") and not self.meta["id"]:
            self.meta["id"] = ev["id"]
        st = ev.get("strix")
        if isinstance(st, dict) and st.get("prefill_ms") is not None:
            self.strix = st
            # the engine repeats its receipt in the finish chunk and the usage chunk:
            # record one per engine call, or the summed timings come out doubled
            if self._receipt_stream is self.current:
                return self._usage(ev)
            self._receipt_stream = self.current
            rec = {"call": kind, **{k: st.get(k) for k in (
                "prefill_ms", "decode_ms", "decode_tokens_per_second", "queue_ms", "mtp_cycles")}}
            sr = st.get("sampling_receipt")
            if isinstance(sr, dict):  # draft acceptance (sampling-v1 engines)
                rec.update({f"draft_{k}": sr.get(k) for k in ("accepted", "rejected", "drafts", "seed")})
            self.receipts.append(rec)
        self._usage(ev)

    def _usage(self, ev):
        if ev.get("usage"):
            self.usage = ev["usage"]
            if self.receipts and self._receipt_stream is self.current:  # this call's own usage
                u = ev["usage"]
                self.receipts[-1]["usage"] = {
                    "prompt": u.get("prompt_tokens"), "completion": u.get("completion_tokens"),
                    "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens")}

    @staticmethod
    def _engine_error(ev):
        err = ev.get("error")
        if err:
            return UpstreamError(502, json.dumps(err, ensure_ascii=False).encode())
        return None

    def _close(self):
        if self.current is not None:
            self.current.close()
            self.current = None

    def _max_tokens(self):
        for key in ("max_completion_tokens", "max_tokens"):  # the engine's precedence
            v = self.req.get(key)
            if v is not None:
                return v
        return self.cfg["default_max_tokens"]

    def _remaining_tokens(self):
        return max(self.cfg["min_continuation_tokens"], int(self._max_tokens() - self.spent_chars / self.cfg["chars_per_token"]))

    def _with_limit(self, req):
        """A retry of this turn gets only the tokens the earlier attempts left (review
        2026-11-25 I5: the nothink re-ask kept the client's full 32,768)."""
        out = dict(req)
        out["max_completion_tokens"] = self._remaining_tokens()
        out.pop("max_tokens", None)
        return out

    def _seen(self):
        if self._first is None:
            self._first = time.monotonic()

    def _timed(self, call, gen):
        rec = {"call": call, "outcome": "aborted"}
        t0, s0 = time.monotonic(), self.spent_chars
        self._first = None
        try:
            res = yield from gen
            rec["outcome"] = res[0] if isinstance(res, tuple) else res
            return res
        except UpstreamError:
            rec["outcome"] = "error"
            raise
        finally:
            rec["wall_s"] = round(time.monotonic() - t0, 2)
            rec["ttft_s"] = round(self._first - t0, 2) if self._first else None
            rec["chars"] = self.spent_chars - s0
            rec["est_tokens"] = round(rec["chars"] / self.cfg["chars_per_token"])
            self.attempt_log.append(rec)

    # ---------- main ----------
    def run(self):
        try:
            yield from self._run()
        finally:
            self._close()

    def _run(self):
        rep = detect.repeated_tool_turns(self.req.get("messages") or [], self.cfg)
        if rep:
            n, tools = rep
            names = ", ".join(t for t in tools if t)
            if self.has_tools and n >= self.cfg["repeat_threshold"] + self.cfg["repeat_escalate_after"]:
                # the note was already sent on the earlier repeats and did not help: this
                # turn answers without tools (bounded: the next turn starts a new run)
                self.req = _with_system(self.req, MODE_C_FINAL.format(n=n, tools=names))
                self.req["tool_choice"] = "none"
                self.has_tools = False
                self.interventions.append({"mode": "C", "repeats": n, "tools": tools, "action": "no_tools"})
            else:
                self.req = _with_system(self.req, MODE_C_NOTE.format(n=n, tools=names))
                self.interventions.append({"mode": "C", "repeats": n, "tools": tools})
        if self.thinking:
            cap_chars = self._budget_for(self.req) * self.cfg["chars_per_token"]
            streak = detect.reasoning_streak(self.req.get("messages") or [], cap_chars, self.cfg)
            if streak:
                self.req = _with_thinking_off(
                    _with_thoughts(self.req, _last_reasoning(self.req), self.cfg["off_thoughts_text"]))
                self.interventions.append({"mode": "B", "trigger": "streak", "action": "thinking_off", **streak})

        req = self.req
        while True:
            outcome, reasoning, held = yield from self._timed("chat", self._chat_attempt(req))
            if outcome == "done":
                return
            if outcome in ("budget", "circular", "leak_open"):
                self.interventions.append({"mode": "B", "trigger": outcome,
                                           "reasoning_chars": len(reasoning),
                                           "est_tokens": round(self._est_tokens(reasoning)),
                                           "budget": self._budget_for(req)})
                outcome, req, reasoning, held = yield from self._finish_after_cut(req, reasoning)
                if outcome == "done":
                    return
            # content loop or empty answer (from the chat attempt or the continuation);
            # `req` is the request that actually failed, so a retry keeps its thinking mode
            empty = outcome == "empty"
            trigger = "empty" if empty else "loop"
            self.attempts += 1
            if self.attempts == 1 and self.cfg["max_retries"] >= 1:
                self.interventions.append({"mode": "A", "trigger": trigger, "action": "nudge",
                                           "discarded_chars": len(held)})
                key = "empty_nudge_text" if empty else "nudge_text"
                nudge = self.cfg[key] if self.has_tools else self.cfg[key + "_no_tools"]
                req = self._with_limit(_with_system(req, nudge))
                continue
            if self.attempts == 2 and self.cfg["max_retries"] >= 2 and self.has_tools and self.engine_ok():
                self.interventions.append({"mode": "A", "trigger": trigger, "action": "forced_dsml"})
                ok = yield from self._forced_dsml(req, reasoning)
                if ok:
                    return
            self.interventions.append({"mode": "A", "trigger": trigger, "action": "abort"})
            yield "content", R3_EMPTY if empty else R3_MESSAGE
            self.finish = "stop"
            yield "finish", "stop"
            return

    def _chat_attempt(self, req):
        """Stream one chat request. Returns (outcome, reasoning, unreleased_content).
        Outcomes: done | budget | circular | loop | leak_open (the turn ended inside
        thinking that leaked through a quoted think tag; the caller continues it) |
        empty (a natural stop with no text and no tool call: nothing to give the client)."""
        cfg = self.cfg
        det = detect.ContentLoopDetector(cfg)
        back = detect.RepetitionBackstop(cfg)
        budget = self._budget_for(req)
        st = {"reasoning": "", "next_circ": 2000}
        held, released = "", 0
        got_calls = False
        lag = cfg["content_holdback_chars"]
        # think-tag leak recovery: None = undecided at a reasoning->content transition,
        # True = content is leaked thinking (routed back to reasoning), False = content
        leak, pend, leak_rec = (None, "", None)

        def add_r(text):
            """Account reasoning text; returns a cut outcome or None."""
            st["reasoning"] += text
            if self._est_tokens(st["reasoning"]) > budget:
                return "budget"
            if len(st["reasoning"]) >= st["next_circ"]:
                st["next_circ"] += 2000
                if detect.reasoning_is_circular(st["reasoning"], cfg):
                    return "circular"
            return None

        self.current = self.up.stream("/v1/chat/completions", req)
        self.upstream_started = True
        for kind, ev in self.current:
            if kind == "comment":
                yield "comment", ev
                continue
            err = self._engine_error(ev)
            if err:
                self._close()
                raise err
            self._receipt(ev, "chat")
            choices = ev.get("choices") or []
            if not choices:
                continue
            ch = choices[0]
            delta = ch.get("delta") or {}
            r = delta.get("reasoning_content")
            c = delta.get("content")
            if r or c:
                self.spent_chars += len(r or "") + len(c or "")
                self._seen()
            if r:
                yield "reasoning", r
                cut = add_r(r)
                if cut:
                    self._close()
                    return cut, st["reasoning"], held[released:]
            if c and st["reasoning"] and leak is not False:
                # at (or inside) leaked thinking: decide, then route to reasoning
                pend += c
                c = ""
                if leak is None:
                    d = detect.continues_quote(st["reasoning"], pend)
                    if d is None:
                        pass
                    elif d:
                        leak = True
                        leak_rec = {"mode": "leak", "action": "reclassified", "chars": 0, "quotes": 1}
                        self.interventions.append(leak_rec)
                        # restore the quoted tag the engine consumed (with the space it
                        # trimmed), defused; it is a quote by definition, never a close
                        restored = (" " if st["reasoning"][-1:].isalnum() else "") + ESCAPED_END_THINK
                        yield "reasoning", restored
                        cut = add_r(restored)
                        if cut:
                            self._close()
                            return cut, st["reasoning"], ""
                    else:
                        leak, c, pend = False, pend, ""
                while leak:
                    k = pend.find(END_THINK)
                    if k == -1:
                        safe = max(0, len(pend) - len(END_THINK))  # a tag may span deltas
                        out, pend = pend[:safe], pend[safe:]
                    else:
                        rest = pend[k + len(END_THINK):]
                        cl = detect.closes_thinking(st["reasoning"] + pend[:k], rest)
                        if cl is None and k > 0:
                            out, pend = pend[:k], pend[k:]  # emit up to the tag, wait for more
                        elif cl is None:
                            break
                        elif not cl:  # another quote of the tag
                            out, pend = pend[:k] + ESCAPED_END_THINK, rest
                            leak_rec["quotes"] += 1
                        else:  # the model's own close: the rest is the answer
                            out, c, pend, leak = pend[:k], rest.lstrip(), "", False
                            leak_rec["closed"] = True
                    if out:
                        leak_rec["chars"] += len(out)
                        yield "reasoning", out
                        cut = add_r(out)
                        if cut:
                            self._close()
                            return cut, st["reasoning"], ""
                    if k == -1 or leak is False:
                        break
            if c:
                held += c
                if det.feed(c) or back.feed(c):
                    self._close()
                    return "loop", st["reasoning"], held[released:]
                cut = _release_point(held, released, len(held) - lag, lag)
                if cut > released:
                    yield "content", held[released:cut]
                    released = cut
            tc = delta.get("tool_calls")
            if tc:
                if pend:  # a calls block means the model did answer
                    if leak:
                        pend = escape_think_tags(pend)
                        yield "reasoning", pend
                        st["reasoning"] += pend
                    else:
                        held += pend
                    pend, leak = "", False
                if released < len(held):
                    yield "content", held[released:]
                    released = len(held)
                self.tool_args_chars += sum(len((c.get("function") or {}).get("arguments") or "") for c in tc)
                got_calls = True
                yield "tool_calls", tc
            fr = ch.get("finish_reason")
            if fr:
                if leak:  # ended inside leaked thinking: no answer yet
                    if pend:
                        pend = escape_think_tags(pend)
                        yield "reasoning", pend
                        st["reasoning"] += pend
                    for kind2, ev2 in self.current:
                        if kind2 == "data":
                            self._receipt(ev2, "chat")
                    self._close()
                    return "leak_open", st["reasoning"], ""
                if pend:
                    held += pend
                if fr == "stop" and not got_calls and not held.strip() and cfg["empty_answer_retry"]:
                    for kind2, ev2 in self.current:  # trailing usage chunk
                        if kind2 == "data":
                            self._receipt(ev2, "chat")
                    self._close()
                    return "empty", st["reasoning"], ""
                if released < len(held):
                    yield "content", held[released:]
                self.finish = fr
                # the engine sends its usage chunk after the finish chunk: drain it
                for kind2, ev2 in self.current:
                    if kind2 == "data":
                        self._receipt(ev2, "chat")
                yield "finish", fr
                return "done", st["reasoning"], ""
        self._close()
        raise UpstreamError(502, b'{"message": "engine stream ended without a finish chunk"}')

    def _completions(self, prompt_ids, max_tokens, prefix="", allow_content=True):
        """Stream raw completions from a token-ID prompt. Content is released with the
        hold-back lag and never includes DSML markup. `prefix` is text already forced
        into the prompt (e.g. an opened calls block) that the parser must see.
        Returns (outcome, full_text, finish, unreleased_content)."""
        cfg = self.cfg
        det = detect.ContentLoopDetector(cfg)
        back = detect.RepetitionBackstop(cfg)
        text, released, fed = prefix, 0, 0
        lag = cfg["content_holdback_chars"]
        finish = None
        # the engine streams raw text here, so it sends no keepalives while the guard
        # holds a calls block back: send our own, which also detects a client that hung up
        ka, last = cfg["guard_keepalive_s"], time.monotonic()
        body = {"model": self.req.get("model"), "prompt": prompt_ids, "max_tokens": max_tokens,
                "stream": True, "stream_options": {"include_usage": True}}
        # a continuation samples like the request it continues (greedy when the
        # request set no temperature, as before)
        body.update(sampling_params(self.req))
        self.current = self.up.stream("/v1/completions", body)
        for kind, ev in self.current:
            if kind == "comment":
                yield "comment", ev
                last = time.monotonic()
                continue
            err = self._engine_error(ev)
            if err:
                self._close()
                raise err
            self._receipt(ev, "completions")
            choices = ev.get("choices") or []
            if not choices:
                continue
            t = choices[0].get("text") or ""
            if t:
                text += t
                self.spent_chars += len(t)
                self._seen()
                # the backstop sees everything, DSML parameter values included
                if back.feed(t):
                    self._close()
                    return "loop", text, None, text[released:]
                safe = dsml.safe_content_prefix(text)
                if safe > fed:
                    if det.feed(text[fed:safe]):
                        self._close()
                        return "loop", text, None, text[released:]
                    fed = safe
                cut = _release_point(text, released, safe - lag, lag) if allow_content else released
                if cut > released:
                    yield "content", text[released:cut]
                    released = cut
                    last = time.monotonic()
            if ka and time.monotonic() - last >= ka:
                yield "comment", ": keepalive"
                last = time.monotonic()
            if choices[0].get("finish_reason"):
                finish = choices[0]["finish_reason"]
                for kind2, ev2 in self.current:  # trailing usage chunk
                    if kind2 == "data":
                        self._receipt(ev2, "completions")
                break
        else:
            self._close()
            raise UpstreamError(502, b'{"message": "engine stream ended without a finish chunk"}')
        self._close()
        content, calls, ok = dsml.parse(text)
        if not ok:
            # an unfinished (cut by max tokens) or malformed calls block: never show its
            # raw markup as text. It would reach the next prompt as real DSML tokens
            # (the engine parses special-token text in messages)
            at = text.find(dsml.CALLS_START)
            if allow_content:  # (a forced call that fails is reported by its caller)
                self.interventions.append({"mode": "tools", "action": "dropped_block",
                                           "chars": len(text) - at, "finish": finish})
            content = text[:at]
        if allow_content and not calls and not content.strip() and finish in (None, "stop") and cfg["empty_answer_retry"]:
            return "empty", text, finish or "stop", ""
        if allow_content and len(content) > released:
            yield "content", content[released:]
        if calls:
            self.tool_args_chars += sum(len(c["function"]["arguments"]) for c in calls)
            yield "tool_calls", [dict(c, index=i) for i, c in enumerate(calls)]
        # like the engine's chat path: only a natural stop becomes tool_calls
        if calls and finish in (None, "stop"):
            finish = "tool_calls"
        return "done", text, finish or "stop", ""

    def _continuation_ids(self, req, generated, markup=""):
        """Engine tokens of the chat prompt + `generated` (the model's own text so far)
        + `markup` (special tokens the guard appends on purpose). None if the engine
        can't provide them, or the generated text quotes special-token text: re-encoding
        it would not reproduce what the model actually generated."""
        if not self.engine_ok() or special_text(generated):
            return None, None
        if has_media(req):  # image rows are virtual ids: /tokenize lists them, /v1/completions cannot take them
            return None, None
        try:
            chat = self.up.tokenize_chat(chat_body_for_tokenize(req))
            return chat + self.up.tokenize_text(escape_think_tags(generated) + markup), len(chat)
        except (UpstreamError, OSError, ValueError):
            return None, None

    def _finish_after_cut(self, req, reasoning):
        """Mode B: close the reasoning and let the model answer.
        Returns (outcome, request_used, reasoning, unreleased_content)."""
        markup = "\n\n" + END_THINK
        mode = self.cut_transition
        if mode == "always" or (mode == "no_tools" and not self.has_tools):
            # the guard's own sentence, at the end of the thinking (not streamed to the client)
            markup = "\n\n" + self.cfg["cut_transition_text"] + markup
            self.interventions[-1]["transition"] = True
        ids, chat_len = self._continuation_ids(req, reasoning, markup)
        if ids is not None:
            self.interventions[-1]["path"] = "continuation"
            outcome, text, finish, held = yield from self._timed(
                "completions", self._completions(ids, self._remaining_tokens()))
            # report the client's prompt and everything generated, not the continuation's prompt
            if self.usage:
                u = dict(self.usage)
                u["prompt_tokens"] = chat_len
                u["completion_tokens"] = (u.get("completion_tokens") or 0) + round(self._est_tokens(reasoning))
                u["total_tokens"] = u["prompt_tokens"] + u["completion_tokens"]
                det = dict(u.get("prompt_tokens_details") or {})
                if det.get("cached_tokens") is not None:
                    det["cached_tokens"] = min(det["cached_tokens"], chat_len)
                    u["prompt_tokens_details"] = det
                self.usage = u
            if outcome in ("loop", "empty"):
                return outcome, req, reasoning, held
            self.finish = finish
            yield "finish", finish
            return "done", req, reasoning, ""
        # tokens unavailable, or the reasoning quotes special-token text: re-ask
        # with thinking off (the budget still applies if the engine thinks anyway)
        self.interventions[-1]["path"] = "nothink"
        # that hides all thinking, the one just cut included, so it goes along as text (0.4.13)
        nreq = self._with_limit(_with_thinking_off(_with_thoughts(req, reasoning, self.cfg["cut_thoughts_text"])))
        outcome, r2, held = yield from self._timed("chat", self._chat_attempt(nreq))
        if outcome == "done":
            return "done", nreq, r2, ""
        return ("empty" if outcome == "empty" else "loop"), nreq, r2, held

    def _forced_dsml(self, req, reasoning):
        """Mode A, step 2: open a tool-call block and let the model fill it in."""
        on, _ = thinking_settings(req)
        close = ""
        if on or reasoning:
            close = ("\n\n" + END_THINK) if reasoning else END_THINK
        ids, _ = self._continuation_ids(req, reasoning or "", close + CALLS_OPEN + "\n")
        if ids is None:
            return False
        outcome, text, finish, _ = yield from self._timed("completions", self._completions(
            ids, self._remaining_tokens(), prefix=dsml.CALLS_START + ">\n", allow_content=False))
        if outcome != "done" or finish != "tool_calls":
            return False
        self.finish = "tool_calls"
        yield "finish", "tool_calls"
        return True
