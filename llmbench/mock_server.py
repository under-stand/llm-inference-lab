from __future__ import annotations

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List


class MockHandler(BaseHTTPRequestHandler):
    server_version = "LLMInferenceMock/0.1"
    protocol_version = "HTTP/1.0"

    def log_message(self, format: str, *args: Any) -> None:
        return

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length) or b"{}")
        max_tokens = max(1, min(int(payload.get("max_tokens", 8)), 512))
        stream = bool(payload.get("stream"))
        words: List[str] = ["mock", "response", "for", "inference", "benchmark"]
        tokens = [words[index % len(words)] for index in range(max_tokens)]
        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            for token in tokens:
                event = {
                    "choices": [{"delta": {"content": token + " "}, "index": 0}]
                }
                self.wfile.write(("data: " + json.dumps(event) + "\n\n").encode("utf-8"))
                self.wfile.flush()
                time.sleep(self.server.token_delay_ms / 1000.0)  # type: ignore[attr-defined]
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return
        response: Dict[str, Any] = {
            "id": "mock-completion",
            "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(tokens)}}],
            "usage": {"prompt_tokens": 8, "completion_tokens": len(tokens), "total_tokens": len(tokens) + 8},
        }
        encoded = json.dumps(response).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a local streaming mock endpoint")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--token-delay-ms", type=float, default=4.0)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), MockHandler)
    server.token_delay_ms = args.token_delay_ms  # type: ignore[attr-defined]
    print("mock server listening on http://%s:%d" % (args.host, args.port), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
