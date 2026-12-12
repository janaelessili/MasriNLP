"""Operational observability, payload cap enforcement, and zero-PII logging middleware."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import threading
import time
import uuid

from fastapi import Request, Response, status
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from backend.app.schemas.responses import ErrorResponse

_SAFE_REQ_ID_RE = re.compile(r"^[A-Za-z0-9\-_]{1,64}$")
_LOG_LOCK = threading.Lock()


def _sanitize_request_id(header_val: str | None) -> str:
    if header_val and _SAFE_REQ_ID_RE.match(header_val.strip()):
        return header_val.strip()
    return str(uuid.uuid4())


def append_operational_log(log_file: Path, record: dict) -> None:
    """Append operational metadata strictly without input text or predictions."""
    with _LOG_LOCK:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with log_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


class ObservabilityMiddleware(BaseHTTPMiddleware):
    """Attach request IDs, enforce HTTP byte size limit, and log operational metadata on F:."""

    def __init__(self, app, *, max_request_bytes: int, log_file: Path, enable_logging: bool = True) -> None:
        super().__init__(app)
        self.max_request_bytes = int(max_request_bytes)
        self.log_file = Path(log_file)
        self.enable_logging = bool(enable_logging)

    async def dispatch(self, request: Request, call_next) -> Response:
        req_id = _sanitize_request_id(request.headers.get("X-Request-ID"))
        request.state.request_id = req_id
        request.state.devices_used = None
        request.state.fallback_count = 0
        request.state.error_category = None

        t0 = time.perf_counter()

        # Fast rejection if declared Content-Length exceeds HTTP body cap
        cl_hdr = request.headers.get("content-length")
        if cl_hdr:
            try:
                if int(cl_hdr) > self.max_request_bytes:
                    return self._emit_413(request, req_id, t0)
            except ValueError:
                pass

        # Read actual body safely when streaming/unknown content-length on write methods
        if request.method in {"POST", "PUT", "PATCH"}:
            body_bytes = await request.body()
            if len(body_bytes) > self.max_request_bytes:
                return self._emit_413(request, req_id, t0)

        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Process-Time-Ms"] = str(elapsed_ms)

        if self.enable_logging:
            meta = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "request_id": req_id,
                "method": request.method,
                "endpoint": request.url.path,
                "status_code": response.status_code,
                "duration_ms": elapsed_ms,
                "devices_used": getattr(request.state, "devices_used", None),
                "fallback_count": getattr(request.state, "fallback_count", 0),
                "error_category": getattr(request.state, "error_category", None),
            }
            try:
                append_operational_log(self.log_file, meta)
            except Exception:
                pass
        return response

    def _emit_413(self, request: Request, req_id: str, t0: float) -> JSONResponse:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        payload = ErrorResponse(
            error="payload_too_large",
            message=f"HTTP request body exceeds max_request_bytes ({self.max_request_bytes} bytes).",
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            request_id=req_id,
        ).model_dump()
        if self.enable_logging:
            try:
                append_operational_log(
                    self.log_file,
                    {
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "request_id": req_id,
                        "method": request.method,
                        "endpoint": request.url.path,
                        "status_code": status.HTTP_413_CONTENT_TOO_LARGE,
                        "duration_ms": elapsed_ms,
                        "devices_used": None,
                        "fallback_count": 0,
                        "error_category": "payload_too_large",
                    },
                )
            except Exception:
                pass
        resp = JSONResponse(status_code=status.HTTP_413_CONTENT_TOO_LARGE, content=payload)
        resp.headers["X-Request-ID"] = req_id
        resp.headers["X-Process-Time-Ms"] = str(elapsed_ms)
        return resp
