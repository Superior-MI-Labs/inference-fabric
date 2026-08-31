from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class HttpResult:
    status: int
    elapsed_ms: float
    headers: dict[str, str]
    body: bytes

    def json(self) -> Any:
        return json.loads(self.body.decode("utf-8"))


def request(
    url: str,
    *,
    method: str = "GET",
    json_body: Any | None = None,
    timeout: float = 2.0,
) -> HttpResult:
    body: bytes | None = None
    headers = {"Accept": "application/json"}
    if json_body is not None:
        body = json.dumps(json_body, separators=(",", ":")).encode("utf-8")
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url=url, data=body, headers=headers, method=method)
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            payload = response.read()
            status = response.status
            response_headers = {k.lower(): v for k, v in response.headers.items()}
    except urllib.error.HTTPError as exc:
        payload = exc.read()
        status = exc.code
        response_headers = {k.lower(): v for k, v in exc.headers.items()}
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return HttpResult(
        status=status,
        elapsed_ms=elapsed_ms,
        headers=response_headers,
        body=payload,
    )
