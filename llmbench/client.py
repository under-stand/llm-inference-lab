from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass
class RequestResult:
    ok: bool
    latency_ms: float
    ttft_ms: Optional[float]
    tpot_ms: Optional[float]
    completion_tokens: int
    text: str
    error: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "latency_ms": round(self.latency_ms, 3),
            "ttft_ms": None if self.ttft_ms is None else round(self.ttft_ms, 3),
            "tpot_ms": None if self.tpot_ms is None else round(self.tpot_ms, 3),
            "completion_tokens": self.completion_tokens,
            "text": self.text,
            "error": self.error,
        }


class OpenAICompatClient:
    def __init__(self, base_url: str, timeout_s: float = 120.0):
        self.endpoint = base_url.rstrip("/") + "/v1/chat/completions"
        self.timeout_s = timeout_s

    def complete(
        self,
        model: str,
        prompt: str,
        max_tokens: int,
        temperature: float = 0.0,
        stream: bool = True,
        seed: Optional[int] = None,
    ) -> RequestResult:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": stream,
        }
        if seed is not None:
            payload["seed"] = seed
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        started = time.perf_counter()
        first_token_at: Optional[float] = None
        pieces = []
        token_count = 0
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                if stream:
                    while True:
                        line = response.readline()
                        if not line:
                            break
                        line = line.strip()
                        if not line or not line.startswith(b"data:"):
                            continue
                        raw = line[5:].strip()
                        if raw == b"[DONE]":
                            break
                        event = json.loads(raw.decode("utf-8"))
                        choices = event.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}
                        content = delta.get("content")
                        if content:
                            if first_token_at is None:
                                first_token_at = time.perf_counter()
                            pieces.append(content)
                            token_count += 1
                        usage = event.get("usage") or {}
                        token_count = max(token_count, int(usage.get("completion_tokens") or 0))
                else:
                    event = json.load(response)
                    choices = event.get("choices") or []
                    if choices:
                        content = (choices[0].get("message") or {}).get("content") or ""
                        pieces.append(content)
                        first_token_at = time.perf_counter()
                    usage = event.get("usage") or {}
                    token_count = int(usage.get("completion_tokens") or 0)
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, ValueError) as exc:
            elapsed = (time.perf_counter() - started) * 1000.0
            return RequestResult(False, elapsed, None, None, token_count, "", str(exc))

        finished = time.perf_counter()
        latency_ms = (finished - started) * 1000.0
        ttft_ms = None if first_token_at is None else (first_token_at - started) * 1000.0
        tpot_ms = None
        if first_token_at is not None and token_count > 1:
            tpot_ms = (finished - first_token_at) * 1000.0 / float(token_count - 1)
        return RequestResult(True, latency_ms, ttft_ms, tpot_ms, token_count, "".join(pieces))
