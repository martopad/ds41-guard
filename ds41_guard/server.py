"""HTTP front end: guards /v1/chat/completions, passes everything else through."""
import argparse
import hashlib
import json
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import __version__, config as config_mod, log as log_mod
from .policy import Turn, sampling_params
from .upstream import Upstream, UpstreamError

HOP = {"connection", "keep-alive", "transfer-encoding", "content-length", "te", "trailer",
       "upgrade", "proxy-authorization", "proxy-authenticate", "host"}

ERROR_MESSAGE = ("[ds41-guard] The engine ended this turn with an error ({detail}). "
                 "Continue from the last completed step.")


def fingerprint(req):
    """Identifies a repeated request (a client retrying the same turn): the model, the
    thinking settings and the last messages. Same fingerprint twice = a retry."""
    keys = {k: req.get(k) for k in ("model", "chat_template_kwargs", "enable_thinking", "reasoning_effort",
                                     "tool_choice")}
    keys["tail"] = (req.get("messages") or [])[-6:]
    keys["n"] = len(req.get("messages") or [])
    data = json.dumps(keys, sort_keys=True, ensure_ascii=False, default=str).encode()
    return hashlib.sha1(data).hexdigest()[:16]


def _log(msg):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), msg, file=sys.stderr, flush=True)


class EngineCheck:
    """Self check for the token-ID continuations: the engine's /tokenize of a chat
    body must give exactly the chat endpoint's prompt_tokens, and /v1/completions must
    accept the IDs. Re-run whenever /v1/models reports a new capabilities_id."""
    CASES = [
        {"messages": [{"role": "system", "content": "You are a test."},
                      {"role": "user", "content": "List /tmp."},
                      {"role": "assistant", "content": "Listing.", "tool_calls": [
                          {"id": "call_1", "type": "function",
                           "function": {"name": "shell", "arguments": "{\"command\": \"ls /tmp <a&b>\"}"}}]},
                      {"role": "tool", "tool_call_id": "call_1", "content": "a\nb"},
                      {"role": "user", "content": "Thanks — now summarise."}],
         "tools": [{"type": "function", "function": {
             "name": "shell", "description": "Run a shell command; quotes \"x\" & <tags>.",
             "parameters": {"type": "object", "properties": {"command": {"type": "string"}},
                            "required": ["command"]}}}]},
    ]
    KWARGS = [None, {"enable_thinking": True, "reasoning_effort": "medium"}]

    def __init__(self, up, interval):
        self.up, self.interval = up, interval
        self.ok = None
        self.caps_id = None

    def __call__(self):
        return self.ok is True

    def check(self, model):
        for case in self.CASES:
            for kw in self.KWARGS:
                body = dict(case, model=model)
                if kw:
                    body["chat_template_kwargs"] = kw
                s1, chat = self.up.post_json("/v1/chat/completions", dict(body, max_tokens=1, stream=False))
                ids = self.up.tokenize_chat(body)
                s2, comp = self.up.post_json("/v1/completions", {"model": model, "prompt": ids, "max_tokens": 1})
                a = (chat or {}).get("usage", {}).get("prompt_tokens")
                b = (comp or {}).get("usage", {}).get("prompt_tokens")
                if s1 != 200 or s2 != 200 or a is None or not (a == len(ids) == b):
                    _log(f"ENGINE CHECK FAIL kwargs={kw} chat={s1}/{a} tokenize={len(ids)} "
                         f"completions={s2}/{b} -> token-ID continuations disabled")
                    return False
        return True

    def loop(self):
        while True:
            try:
                status, models = self.up.get_json("/v1/models")
                caps = model = None
                if status == 200:
                    first = ((models or {}).get("data") or [{}])[0]
                    caps, model = first.get("capabilities_id"), first.get("id")
                if status != 200:
                    if self.ok is not None:
                        _log("engine unreachable; engine check reset")
                    self.ok, self.caps_id = None, None
                elif caps != self.caps_id or self.ok is None:
                    self.ok = self.check(model or "deepseek-v4.1-flash")
                    self.caps_id = caps
                    _log(f"engine check: {'OK' if self.ok else 'FAILED'} (capabilities_id={caps})")
            except Exception as e:  # engine down / restarting
                if self.ok is not None:
                    _log(f"engine check error: {e!r}")
                self.ok, self.caps_id = None, None
            time.sleep(self.interval if self.ok is not None else 5)


class RepeatCounter:
    """How many times the same request fingerprint arrived in the last `window` seconds
    (0 for a new request). Used as the sampling seed of a client's retry."""

    def __init__(self, window):
        self.window, self.seen_at, self.lock = window, {}, threading.Lock()

    def seen(self, fp):
        now = time.time()
        with self.lock:
            self.seen_at = {k: [t for t in v if now - t < self.window] for k, v in self.seen_at.items()}
            self.seen_at = {k: v for k, v in self.seen_at.items() if v}
            hits = self.seen_at.setdefault(fp, [])
            n = len(hits)
            hits.append(now)
            return n


# A think tag in the released answer: raw, defused with a space ("</ think>") or with the harness
# plugin's zero-width space. The guard reroutes leaked thinking, so one in the answer is a leak that got
# through (or a legitimate quote); logged for a hand audit, never acted on (0.4.9).
_THINK_TAG = re.compile(r"<[\s\u200b]*/?[\s\u200b]*think[\s\u200b]*>")
_CODE_SPAN = re.compile(r"(`+)(?!`)(.+?)(?<!`)\1(?!`)")  # an inline code span: a backtick run closed by a run of the same length


def think_tags_in(text):
    """(count, count outside code, first position) of think tags in `text`. A tag inside an inline code span
    (`x`, ``x``) or a ``` fence counts as inside code (a quote)."""
    n = out = 0
    first = None
    fence = False
    pos = 0
    for line in text.split("\n"):
        if line.lstrip().startswith("```"):
            fence = not fence
        spans = [(c.start(), c.end()) for c in _CODE_SPAN.finditer(line)]
        for m in _THINK_TAG.finditer(line):
            n += 1
            first = pos + m.start() if first is None else first
            if not fence and not any(a <= m.start() < b for a, b in spans):
                out += 1
        pos += len(line) + 1
    return n, out, first


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "ds41-guard/" + __version__

    def log_message(self, fmt, *args):  # quiet access log
        pass

    # ---------- plumbing ----------
    def _body(self):
        if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
            data = b""
            while True:
                size = int(self.rfile.readline().split(b";")[0].strip() or b"0", 16)
                if size == 0:
                    while self.rfile.readline() not in (b"\r\n", b"\n", b""):
                        pass  # trailers
                    return data
                data += self.rfile.read(size)
                self.rfile.readline()
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else b""

    def _start_chunked(self, status, ctype, extra=None):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "close")
        for k, v in (extra or []):
            self.send_header(k, v)
        self.end_headers()
        self.close_connection = True

    def _chunk(self, data):
        if isinstance(data, str):
            data = data.encode()
        if data:
            self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
            self.wfile.flush()

    def _end_chunks(self):
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def _send_json(self, status, obj):
        data = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        self.wfile.write(data)

    # ---------- routes ----------
    def do_GET(self):
        self._passthrough(b"")

    def do_DELETE(self):
        self._passthrough(self._body())

    def do_POST(self):
        body = self._body()
        if self.path.split("?")[0] == "/v1/chat/completions" and \
                (self.headers.get("x-ds41-guard") or "").lower() != "off":
            try:
                req = json.loads(body or b"{}")
            except ValueError:
                return self._passthrough(body)
            if not isinstance(req, dict):
                return self._passthrough(body)  # the engine answers with its own 400
            return self._guarded(req)
        self._passthrough(body)

    def _passthrough(self, body):
        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
        if body:
            headers["Content-Length"] = str(len(body))
        try:
            conn, resp = self.server.up.request(self.command, self.path, body=body or None, headers=headers)
        except OSError as e:
            return self._send_json(502, {"error": {"message": f"ds41-guard: upstream unreachable: {e}"}})
        try:
            extra = [(k, v) for k, v in resp.getheaders() if k.lower() not in HOP and k.lower() != "content-type"]
            self._start_chunked(resp.status, resp.getheader("Content-Type") or "application/octet-stream", extra)
            while True:
                data = resp.read1(65536) if hasattr(resp, "read1") else resp.read(65536)
                if not data:
                    break
                self._chunk(data)
            self._end_chunks()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            conn.close()

    def _guarded(self, req):
        srv = self.server
        t0 = time.time()
        fp = fingerprint(req)
        turn = Turn(req, srv.cfg, srv.up, srv.engine, retry_index=srv.repeats.seen(fp) if getattr(srv, "repeats", None) else 0)
        stream = bool(req.get("stream"))
        gen = turn.run()
        reasoning, content, calls = [], [], []
        started = False
        finished = False
        status = 200
        error = None
        # client-visible silence (0.4.9): the time to the first event, and the longest gap between events with the
        # kind of event before it; the engine streams nothing while it writes a tool call
        tick = {"t": time.monotonic(), "kind": "start", "first": None, "gap": 0.0, "after": None}

        def chunk_obj(delta, finish=None, extra=None):
            o = {"id": turn.meta["id"] or "chatcmpl-ds41guard", "object": "chat.completion.chunk",
                 "created": turn.meta["created"], "model": turn.meta["model"],
                 "choices": [{"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish}]}
            if extra:
                o.update(extra)
            return "data: " + json.dumps(o, ensure_ascii=False) + "\n\n"

        def guard_field():
            return {"ds41_guard": {"version": __version__, "interventions": turn.interventions}}

        def end_stream(finish):
            extra = guard_field()
            if turn.strix:
                extra["strix"] = turn.strix
            self._chunk(chunk_obj({}, finish=finish, extra=extra))
            if turn.usage and (req.get("stream_options") or {}).get("include_usage"):
                u = {"id": turn.meta["id"], "object": "chat.completion.chunk",
                     "created": turn.meta["created"], "model": turn.meta["model"],
                     "choices": [], "usage": turn.usage}
                if turn.strix:
                    u["strix"] = turn.strix
                self._chunk("data: " + json.dumps(u, ensure_ascii=False) + "\n\n")
            self._chunk("data: [DONE]\n\n")
            self._end_chunks()

        def graceful_stop(detail):
            """End the turn cleanly once the engine has accepted the request. An HTTP
            error or a dropped stream makes the client retry the whole request from
            scratch, and under greedy decoding that repeats the same failure."""
            nonlocal started
            turn.interventions.append({"mode": "error", "action": "graceful_stop", "error": detail[:300]})
            turn.finish = "stop"
            msg = ERROR_MESSAGE.format(detail=detail[:200])
            content.append("\n\n" + msg)
            if stream:
                try:
                    if not started:
                        self._start_chunked(200, "text/event-stream", [("Cache-Control", "no-cache")])
                        self._chunk(chunk_obj({"role": "assistant", "content": ""}))
                    self._chunk(chunk_obj({"content": "\n\n" + msg}))
                    end_stream("stop")
                except OSError:
                    pass
            started = True

        try:
            for kind, val in gen:
                now = time.monotonic()
                if tick["first"] is None:
                    tick["first"] = now - tick["t"]
                elif now - tick["t"] > tick["gap"]:
                    tick["gap"], tick["after"] = now - tick["t"], tick["kind"]
                tick["t"], tick["kind"] = now, kind
                if stream and not started:
                    self._start_chunked(200, "text/event-stream", [("Cache-Control", "no-cache")])
                    self._chunk(chunk_obj({"role": "assistant", "content": ""}))
                    started = True
                if kind == "reasoning":
                    reasoning.append(val)
                    if stream:
                        self._chunk(chunk_obj({"reasoning_content": val}))
                elif kind == "content":
                    content.append(val)
                    if stream:
                        self._chunk(chunk_obj({"content": val}))
                elif kind == "tool_calls":
                    for c in val:
                        c = dict(c)
                        c.setdefault("index", len(calls))
                        calls.append(c)
                        if stream:
                            self._chunk(chunk_obj({"tool_calls": [c]}))
                elif kind == "comment":
                    if stream:
                        self._chunk(val + "\n\n")
                elif kind == "finish":
                    finished = True
                    if stream:
                        end_stream(val)
        except UpstreamError as e:
            status, error = e.status, e.body.decode("utf-8", "replace")
            if not started and not turn.upstream_started:
                # rejected up front (bad request, engine down): forward the engine's answer
                try:
                    self._send_json(e.status, json.loads(error))
                except ValueError:
                    self._send_json(e.status, {"error": {"message": error}})
            elif not finished:
                _log(f"upstream error mid-turn: {error[:300]}")
                graceful_stop(f"HTTP {e.status}: {error}")
        except (BrokenPipeError, ConnectionResetError):
            error = "client disconnected"
        except Exception as e:  # never leave the client hanging
            error = repr(e)
            _log(f"turn error: {error}")
            if not started and not turn.upstream_started:
                self._send_json(502, {"error": {"message": f"ds41-guard: {error}"}})
            elif not finished:
                graceful_stop(error)
        finally:
            gen.close()

        if not stream and (error is None or turn.finish):
            try:
                self._send_json(200, self._aggregate(turn, reasoning, content, calls))
            except (BrokenPipeError, ConnectionResetError):
                error = error or "client disconnected"

        n_tags, n_out, first_tag = think_tags_in("".join(content))
        if n_tags:
            turn.interventions.append({"mode": "watch", "action": "tag_in_answer", "count": n_tags,
                                       "outside_code": n_out, "first_at": first_tag, "content_chars": sum(map(len, content))})
        record = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "id": turn.meta["id"],
                  "version": __version__, "fingerprint": fp, "attempts": turn.attempt_log,
                  "model": turn.meta["model"], "stream": stream, "thinking": turn.thinking,
                  "effort": turn.effort_label, "budget": turn.budget,
                  "messages": len(req.get("messages") or []), "finish": turn.finish,
                  "interventions": turn.interventions, "receipts": turn.receipts, "usage": turn.usage,
                  "reasoning_chars": sum(map(len, reasoning)), "content_chars": sum(map(len, content)),
                  "tool_calls": len(calls), "wall_s": round(time.time() - t0, 2),
                  "first_event_s": round(tick["first"], 2) if tick["first"] is not None else None,
                  "max_gap_s": round(tick["gap"], 2), "max_gap_after": tick["after"],
                  "sampling": sampling_params(turn.req), "tool_args_chars": turn.tool_args_chars,
                  "status": status, "error": error, "engine_check": srv.engine.ok}
        try:
            if turn.interventions:
                srv.log.turn(record, request=req,
                             response={"reasoning": "".join(reasoning), "content": "".join(content),
                                       "tool_calls": calls})
                _log(f"intervention id={turn.meta['id']} {json.dumps(turn.interventions)}")
            else:
                srv.log.turn(record)
        except OSError as e:
            _log(f"log write failed: {e!r}")

    @staticmethod
    def _aggregate(turn, reasoning, content, calls):
        """Non-stream response in the engine's shape (api.cpp chat_completions)."""
        text = "".join(content)
        if calls and text.endswith("\n\n"):
            text = text[:-2]  # engine non-stream content excludes the "\n\n" before a calls block
        msg = {"role": "assistant", "content": None if (calls and not text) else text}
        if reasoning or turn.thinking:
            msg["reasoning_content"] = "".join(reasoning)
        if calls:
            msg["tool_calls"] = [{k: v for k, v in c.items() if k != "index"} for c in calls]
        out = {"id": turn.meta["id"], "object": "chat.completion", "created": turn.meta["created"],
               "model": turn.meta["model"],
               "choices": [{"index": 0, "message": msg, "logprobs": None, "finish_reason": turn.finish}],
               "ds41_guard": {"version": __version__, "interventions": turn.interventions}}
        if turn.usage:
            out["usage"] = turn.usage
        if turn.strix:
            out["strix"] = turn.strix
        return out


class Server(ThreadingHTTPServer):
    daemon_threads = True


def main(argv=None):
    ap = argparse.ArgumentParser(description="DS41 loop guard")
    ap.add_argument("--config")
    a = ap.parse_args(argv)
    cfg = config_mod.load(a.config)
    srv = Server((cfg["listen_host"], cfg["listen_port"]), Handler)
    srv.cfg = cfg
    srv.up = Upstream(cfg["upstream"], cfg["upstream_timeout_s"])
    srv.log = log_mod.TurnLog(cfg)
    srv.engine = EngineCheck(srv.up, cfg["engine_check_interval_s"])
    srv.repeats = RepeatCounter(cfg["retry_window_s"])
    threading.Thread(target=srv.engine.loop, daemon=True).start()
    _log(f"ds41-guard {__version__} listening on {cfg['listen_host']}:{cfg['listen_port']} "
         f"-> {cfg['upstream']}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
