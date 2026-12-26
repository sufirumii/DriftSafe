"""A local fake OpenAI-compatible model server for integration tests.

Runs a real HTTP server on 127.0.0.1 in a background thread and records
every request body it receives, so tests can prove what was (or was not)
sent to the "model".
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


class FakeModelServer:
    """Scripted responses for /v1/chat/completions (and /tokenize)."""

    def __init__(
        self,
        replies: list[Any] | None = None,
        delay: float = 0.0,
        tokenize: bool = False,
    ) -> None:
        """``replies`` items: a str (assistant content), an int (status to
        return that many times), or a callable taking the request JSON and
        returning a str."""
        self._replies: list[Any] = list(replies or [])
        self._delay = delay
        self._tokenize = tokenize
        self.requests: list[dict[str, Any]] = []
        self.raw_bodies: list[str] = []
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler_class())
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def _handler_class(self) -> type[BaseHTTPRequestHandler]:
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # http.server API name
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8", errors="replace")
                server.raw_bodies.append(raw)
                try:
                    body = json.loads(raw)
                except json.JSONDecodeError:
                    body = {}
                server.requests.append(
                    {"path": self.path, "body": body, "headers": dict(self.headers)}
                )
                if server._delay:
                    time.sleep(server._delay)
                if self.path == "/tokenize":
                    if server._tokenize:
                        content = body.get("content", "")
                        payload = {"tokens": list(range(len(content) // 4))}
                        self._send(200, payload)
                    else:
                        self._send(404, {"error": "no tokenize"})
                    return
                if self.path != "/v1/chat/completions":
                    self._send(404, {"error": "unknown path"})
                    return
                reply = server._next_reply()
                if reply is None:
                    self._send(500, {"error": "no scripted reply left"})
                    return
                if isinstance(reply, int):
                    self._send(reply, {"error": f"status {reply}"})
                    return
                if callable(reply):
                    reply = reply(body)
                self._send(
                    200,
                    {"choices": [{"message": {"role": "assistant", "content": str(reply)}}]},
                )

            def _send(self, status: int, payload: dict[str, Any]) -> None:
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format: str, *args: Any) -> None:
                # Keep test output quiet.
                return

        return Handler

    def _next_reply(self) -> Any:
        if self._replies:
            return self._replies.pop(0)
        return "safe"

    def start(self) -> FakeModelServer:
        self._thread.start()
        return self

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)

    @property
    def port(self) -> int:
        return self._server.server_address[1]

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    @property
    def prompts_sent(self) -> list[str]:
        return [r["body"].get("messages", [{}])[0].get("content", "") for r in self.requests]

    def __enter__(self) -> FakeModelServer:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()
