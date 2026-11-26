"""HTTP-layer tests: a real guard server in front of a scripted fake engine.

Covers SSE ordering (finish -> usage -> [DONE]), include_usage gating, error paths
after the stream has started (HTTP errors and engine error events end the turn
cleanly, never a truncated stream), non-stream aggregation in the engine's shape,
request-body handling, passthrough, the engine self check, logging and config.
"""
import http.client
import json
import socket
import struct
import os
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ds41_guard import config, log as log_mod, server  # noqa: E402
from ds41_guard.upstream import Upstream  # noqa: E402


# ---------------- fake engine ----------------
class FakeEngine(BaseHTTPRequestHandler):
    """Pops one scripted reply per request:
       ("sse", [event, ...])   event = dict (sent as data:) or str (raw line)
       ("json", status, obj)"""
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _reply(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else b""
        self.server.seen.append((self.command, self.path, body))
        script = self.server.script.pop(0)
        if script[0] == "json":
            data = json.dumps(script[2]).encode()
            self.send_response(script[1])
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if script[0] == "rst":  # stream some events, then reset the connection
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for ev in script[1]:
                self.wfile.write(("data: " + json.dumps(ev) + "\n\n").encode())
            self.wfile.flush()
            self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            self.connection.close()
            self.close_connection = True
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        delay = script[2] if len(script) > 2 else 0
        try:
            for ev in script[1]:
                line = ev if isinstance(ev, str) else "data: " + json.dumps(ev)
                self.wfile.write((line + "\n\n").encode())
                self.wfile.flush()
                if delay:
                    time.sleep(delay)
        except (BrokenPipeError, ConnectionResetError):
            self.server.disconnects += 1
        self.close_connection = True

    do_GET = do_POST = _reply

    def finish(self):
        try:
            super().finish()
        except OSError:
            pass  # the "rst" script closed the socket itself


def chat(delta=None, finish=None, **extra):
    e = {"id": "chatcmpl-e", "object": "chat.completion.chunk",
         "choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}]}
    e.update(extra)
    return e


USAGE = {"id": "chatcmpl-e", "choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
         "strix": {"prefill_ms": 1.0, "decode_ms": 2.0, "decode_tokens_per_second": 50.0, "extra_field": 7}}
TOOL = {"index": 0, "id": "call_1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}
BODY = {"model": "deepseek-v4.1-flash-tp2", "stream": True,
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}]}


class _Ok:
    ok = True

    def __call__(self):
        return True


class ServerCase(unittest.TestCase):
    def setUp(self):
        self.engine = ThreadingHTTPServer(("127.0.0.1", 0), FakeEngine)
        self.engine.daemon_threads = True
        self.engine.script, self.engine.seen, self.engine.disconnects = [], [], 0
        threading.Thread(target=self.engine.serve_forever, daemon=True).start()
        self.tmp = tempfile.TemporaryDirectory()
        cfg = config.load("/nonexistent")
        cfg["log_dir"] = self.tmp.name
        self.guard = server.Server(("127.0.0.1", 0), server.Handler)
        self.guard.cfg = cfg
        self.guard.up = Upstream(f"http://127.0.0.1:{self.engine.server_address[1]}", 30)
        self.guard.log = log_mod.TurnLog(cfg)
        self.guard.engine = _Ok()
        threading.Thread(target=self.guard.serve_forever, daemon=True).start()

    def tearDown(self):
        self.guard.shutdown()
        self.guard.server_close()
        self.engine.shutdown()
        self.engine.server_close()
        self.tmp.cleanup()

    def post(self, body, path="/v1/chat/completions", raw=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.guard.server_address[1], timeout=30)
        try:
            data = raw if raw is not None else json.dumps(body).encode()
            c.request("POST", path, body=data, headers=dict({"Content-Type": "application/json"}, **(headers or {})))
            r = c.getresponse()
            return r.status, r.read().decode()
        finally:
            c.close()

    @staticmethod
    def sse(text):
        out = []
        for block in text.split("\n\n"):
            block = block.strip()
            if block.startswith("data:"):
                p = block[5:].strip()
                out.append(p if p == "[DONE]" else json.loads(p))
        return out

    def turns(self, n=1, wait_s=5.0):
        # The server writes the turn record after the response ends, so the client can
        # get here first: wait for at least n complete records.
        deadline = time.time() + wait_s
        while True:
            f = [x for x in os.listdir(self.tmp.name) if x.startswith("turns-")]
            rows = []
            if f:
                with open(os.path.join(self.tmp.name, f[0])) as fh:
                    rows = [json.loads(l) for l in fh if l.endswith("\n")]
            if len(rows) >= n or time.time() > deadline:
                return rows
            time.sleep(0.02)


class TestStreaming(ServerCase):
    def test_order_finish_usage_done(self):
        self.engine.script = [("sse", [chat({"content": "Hi."}), chat(finish="stop"), USAGE, "data: [DONE]"])]
        status, text = self.post(dict(BODY, stream_options={"include_usage": True}))
        ev = self.sse(text)
        self.assertEqual(status, 200)
        self.assertEqual(ev[-1], "[DONE]")
        fin = ev[-3]
        self.assertEqual(fin["choices"][0]["finish_reason"], "stop")
        self.assertEqual(fin["ds41_guard"]["interventions"], [])
        self.assertEqual(fin["strix"]["extra_field"], 7)  # the engine's full receipt
        self.assertEqual(ev[-2]["usage"]["prompt_tokens"], 10)
        self.assertEqual(ev[-2]["strix"]["extra_field"], 7)

    def test_usage_only_when_asked(self):
        self.engine.script = [("sse", [chat({"content": "Hi."}), chat(finish="stop"), USAGE, "data: [DONE]"])]
        ev = self.sse(self.post(BODY)[1])
        self.assertFalse(any(isinstance(e, dict) and "usage" in e for e in ev))
        # but the engine is always asked, so the guard can log it
        sent = json.loads(self.engine.seen[0][2])
        self.assertTrue(sent["stream_options"]["include_usage"])

    def test_keepalive_comments_forwarded(self):
        self.engine.script = [("sse", [": keepalive", chat({"content": "x"}), chat(finish="stop"), "data: [DONE]"])]
        status, text = self.post(BODY)
        self.assertIn(": keepalive", text)

    def test_upstream_http_error_mid_turn_ends_cleanly(self):
        # review F2: a budget cut, then the continuation fails with HTTP 400
        spiral = "".join(f"{i}. item {i} checked; fine.\n" for i in range(400))
        events = [chat({"reasoning_content": spiral[i:i + 60]}) for i in range(0, len(spiral), 60)]
        self.engine.script = [
            ("sse", events + [chat(finish="length"), "data: [DONE]"]),
            ("json", 200, {"tokens": [1, 2, 3], "count": 3}),      # tokenize chat
            ("json", 200, {"tokens": [4, 5], "count": 2}),         # tokenize reasoning + </think>
            ("json", 400, {"error": {"message": "prompt of N tokens does not fit the context"}}),
        ]
        body = dict(BODY, chat_template_kwargs={"enable_thinking": True, "reasoning_effort": "low"})
        status, text = self.post(body)
        ev = self.sse(text)
        self.assertEqual(ev[-1], "[DONE]")
        fin = ev[-2]
        self.assertEqual(fin["choices"][0]["finish_reason"], "stop")
        modes = [i["mode"] for i in fin["ds41_guard"]["interventions"]]
        self.assertEqual(modes, ["B", "error"])
        self.assertIn("does not fit", "".join(e["choices"][0]["delta"].get("content", "")
                                              for e in ev[:-1] if e.get("choices")))
        self.assertEqual(self.turns()[-1]["status"], 400)

    def test_engine_error_event_mid_stream_ends_cleanly(self):
        # review F10: the engine reports errors as a data event, then a normal finish
        self.engine.script = [("sse", [chat({"content": "partial\n"}),
                                       {"error": {"message": "native prefill failed", "type": "server_error"}},
                                       chat(finish="stop"), "data: [DONE]"])]
        ev = self.sse(self.post(BODY)[1])
        fin = ev[-2]
        self.assertEqual([i["mode"] for i in fin["ds41_guard"]["interventions"]], ["error"])
        self.assertIn("native prefill failed", json.dumps(fin))

    def test_truncated_engine_stream_is_an_error(self):
        self.engine.script = [("sse", [chat({"content": "partial\n"})])]  # no finish, no [DONE]
        ev = self.sse(self.post(BODY)[1])
        self.assertEqual(ev[-1], "[DONE]")
        self.assertEqual(ev[-2]["ds41_guard"]["interventions"][0]["mode"], "error")

    def test_client_disconnect_cancels_the_engine_stream(self):
        lines = [chat({"content": f"line {i}\n"}) for i in range(400)]
        self.engine.script = [("sse", lines + [chat(finish="stop"), "data: [DONE]"], 0.01)]
        c = http.client.HTTPConnection("127.0.0.1", self.guard.server_address[1], timeout=30)
        c.request("POST", "/v1/chat/completions", body=json.dumps(BODY).encode(),
                  headers={"Content-Type": "application/json"})
        r = c.getresponse()
        r.read1(64)
        r.close()
        c.close()
        deadline = time.time() + 10
        while time.time() < deadline and not self.engine.disconnects:
            time.sleep(0.05)
        self.assertEqual(self.engine.disconnects, 1)  # the guard closed its upstream socket

    def test_engine_reset_mid_stream_ends_cleanly(self):
        # review 2026-11-25 I2: an engine RST was taken for a client disconnect, so the
        # client got a truncated stream (opencode retries those up to 10 times)
        self.engine.script = [("rst", [chat({"content": "partial\n"})])]
        ev = self.sse(self.post(BODY)[1])
        self.assertEqual(ev[-1], "[DONE]")
        self.assertEqual(ev[-2]["choices"][0]["finish_reason"], "stop")
        self.assertEqual(ev[-2]["ds41_guard"]["interventions"][0]["mode"], "error")
        rec = self.turns()[-1]
        self.assertNotEqual(rec["error"], "client disconnected")
        self.assertEqual(rec["version"], server.__version__)
        self.assertEqual(len(rec["fingerprint"]), 16)
        self.assertEqual(rec["attempts"][0]["outcome"], "error")

    def test_http_error_before_start_is_forwarded(self):
        self.engine.script = [("json", 400, {"error": {"message": "messages must be a non-empty array"}})]
        status, text = self.post(BODY)
        self.assertEqual(status, 400)
        self.assertIn("non-empty", text)


class TestNonStream(ServerCase):
    def test_tool_call_only_message_matches_engine_shape(self):
        self.engine.script = [("sse", [chat({"content": "\n\n"}), chat({"tool_calls": [TOOL]}),
                                       chat(finish="tool_calls"), USAGE, "data: [DONE]"])]
        status, text = self.post(dict(BODY, stream=False))
        out = json.loads(text)
        msg = out["choices"][0]["message"]
        self.assertIsNone(msg["content"])
        self.assertNotIn("index", msg["tool_calls"][0])
        self.assertNotIn("reasoning_content", msg)  # thinking off
        self.assertEqual(out["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(out["usage"]["total_tokens"], 12)

    def test_thinking_message_has_reasoning_field(self):
        self.engine.script = [("sse", [chat({"content": "Answer."}), chat(finish="stop"), "data: [DONE]"])]
        body = dict(BODY, stream=False, chat_template_kwargs={"enable_thinking": True})
        msg = json.loads(self.post(body)[1])["choices"][0]["message"]
        self.assertEqual(msg["reasoning_content"], "")
        self.assertEqual(msg["content"], "Answer.")

    def test_engine_error_after_output_returns_the_stopped_turn(self):
        self.engine.script = [("sse", [chat({"content": "partial\n"}),
                                       {"error": {"message": "boom"}}, chat(finish="stop")])]
        out = json.loads(self.post(dict(BODY, stream=False))[1])
        self.assertEqual(out["choices"][0]["finish_reason"], "stop")
        self.assertIn("boom", out["choices"][0]["message"]["content"])


class TestRequests(ServerCase):
    def test_non_object_json_passes_through(self):
        self.engine.script = [("json", 400, {"error": {"message": "the request body must be a JSON object"}})]
        status, text = self.post(None, raw=b"[1, 2]")
        self.assertEqual(status, 400)
        self.assertEqual(self.engine.seen[0][2], b"[1, 2]")

    def test_chunked_request_body(self):
        self.engine.script = [("sse", [chat({"content": "ok"}), chat(finish="stop"), "data: [DONE]"])]
        payload = json.dumps(BODY).encode()
        chunked = b"%x\r\n%s\r\n0\r\n\r\n" % (len(payload), payload)
        status, text = self.post(None, raw=chunked, headers={"Transfer-Encoding": "chunked"})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(self.engine.seen[0][2])["messages"], BODY["messages"])

    def test_bypass_header_and_passthrough(self):
        self.engine.script = [("json", 200, {"raw": True}), ("json", 200, {"data": [{"id": "m"}]})]
        status, text = self.post(BODY, headers={"x-ds41-guard": "off"})
        self.assertEqual(json.loads(text), {"raw": True})
        c = http.client.HTTPConnection("127.0.0.1", self.guard.server_address[1], timeout=10)
        c.request("GET", "/v1/models")
        self.assertEqual(json.loads(c.getresponse().read())["data"][0]["id"], "m")
        c.close()


class FakeCheckUpstream:
    def __init__(self, chat_pt, ids_len, comp_pt):
        self.chat_pt, self.ids_len, self.comp_pt = chat_pt, ids_len, comp_pt

    def post_json(self, path, body):
        if path == "/v1/chat/completions":
            return 200, {"usage": {"prompt_tokens": self.chat_pt}}
        return 200, {"usage": {"prompt_tokens": self.comp_pt}}

    def tokenize_chat(self, body):
        return list(range(self.ids_len))


class TestEngineCheck(unittest.TestCase):
    def test_agreement_required(self):
        self.assertTrue(server.EngineCheck(FakeCheckUpstream(31, 31, 31), 30).check("m"))
        self.assertFalse(server.EngineCheck(FakeCheckUpstream(31, 30, 30), 30).check("m"))
        self.assertFalse(server.EngineCheck(FakeCheckUpstream(31, 31, 32), 30).check("m"))


class TestLogAndConfig(unittest.TestCase):
    def test_capture_names_unique_and_concurrent_prune(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = dict(config.load("/nonexistent"), log_dir=d, log_retention_days=0)
            tl = log_mod.TurnLog(cfg)
            errors = []

            def work():
                try:
                    for _ in range(20):
                        tl._last_prune = 0  # force a prune on every call
                        tl.turn({"id": None}, request={"x": 1}, response={})
                except Exception as e:  # noqa: BLE001
                    errors.append(e)
            ts = [threading.Thread(target=work) for _ in range(4)]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            self.assertEqual(errors, [])

    def test_capture_size_cap(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = dict(config.load("/nonexistent"), log_dir=d, log_max_capture_mb=0)
            tl = log_mod.TurnLog(cfg)
            for i in range(3):
                tl._last_prune = 0
                tl.turn({"id": f"t{i}"}, request={"big": "x" * 1000}, response={})
                time.sleep(0.01)
            self.assertLessEqual(len(os.listdir(os.path.join(d, "captures"))), 1)

    def test_config_nested_merge(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump({"budget_by_effort": {"low": 999}, "listen_port": 1234}, f)
        try:
            cfg = config.load(f.name)
            self.assertEqual(cfg["budget_by_effort"]["low"], 999)
            self.assertEqual(cfg["budget_by_effort"]["max"], 8192)  # other keys kept
            self.assertEqual(cfg["listen_port"], 1234)
        finally:
            os.unlink(f.name)


if __name__ == "__main__":
    unittest.main()
