"""Minimal HTTP client for the strix engine (stdlib only).

Closing an in-flight stream closes the socket; the engine sees client_gone()
and cancels the generation (api.cpp ticket->cancel()).
"""
import http.client
import json
import urllib.parse


class Upstream:
    def __init__(self, base, timeout):
        u = urllib.parse.urlparse(base)
        self.host, self.port = u.hostname, u.port or 80
        self.timeout = timeout

    def _conn(self):
        return http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)

    def request(self, method, path, body=None, headers=None):
        """Raw passthrough: returns (conn, response). Caller reads and closes."""
        conn = self._conn()
        conn.request(method, path, body=body, headers=headers or {})
        return conn, conn.getresponse()

    def get_json(self, path):
        conn = self._conn()
        try:
            conn.request("GET", path)
            r = conn.getresponse()
            return r.status, json.loads(r.read() or b"null")
        finally:
            conn.close()

    def post_json(self, path, body):
        conn = self._conn()
        try:
            conn.request("POST", path, body=json.dumps(body).encode(),
                         headers={"Content-Type": "application/json"})
            r = conn.getresponse()
            return r.status, json.loads(r.read() or b"null")
        finally:
            conn.close()

    def stream(self, path, body):
        return SSEStream(self._conn(), path, body)

    def _tokens(self, body):
        status, out = self.post_json("/tokenize", body)
        if status != 200 or not isinstance(out, dict) or not isinstance(out.get("tokens"), list):
            raise UpstreamError(status, json.dumps(out).encode())
        return out["tokens"]

    def tokenize_chat(self, chat_body):
        """Token IDs of the engine's rendered chat prompt (generation prompt included)."""
        return self._tokens(chat_body)

    def tokenize_text(self, text):
        """Token IDs of plain text (special-token text is parsed; no BOS is added)."""
        return self._tokens({"prompt": text}) if text else []


class UpstreamError(Exception):
    def __init__(self, status, body):
        super().__init__(f"upstream HTTP {status}")
        self.status, self.body = status, body


class SSEStream:
    """Iterates ("data", dict) / ("comment", str) events; close() cancels."""

    def __init__(self, conn, path, body):
        self.conn = conn
        conn.request("POST", path, body=json.dumps(body).encode(),
                     headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
        self.resp = conn.getresponse()
        if self.resp.status != 200:
            data = self.resp.read()
            conn.close()
            raise UpstreamError(self.resp.status, data)
        self.closed = False

    def __iter__(self):
        try:
            while not self.closed:
                try:
                    line = self.resp.readline()
                except (OSError, http.client.HTTPException) as e:
                    # a reset, timeout or broken chunking on the ENGINE side. Raised as an
                    # engine error so the turn ends cleanly; left as ConnectionResetError
                    # it would be mistaken for the client hanging up, the client's stream
                    # would end with no finish, and opencode would retry the whole turn.
                    if self.closed:
                        return
                    raise UpstreamError(502, json.dumps(
                        {"message": f"engine stream read failed: {e!r}"}).encode()) from e
                if not line:
                    return
                line = line.decode("utf-8", "replace").rstrip("\r\n")
                if not line:
                    continue
                if line.startswith("data:"):
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        return
                    try:
                        yield "data", json.loads(payload)
                    except ValueError:
                        continue
                else:
                    yield "comment", line
        finally:
            self.close()

    def close(self):
        if not self.closed:
            self.closed = True
            try:
                self.conn.close()
            except OSError:
                pass
