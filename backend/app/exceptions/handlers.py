"""Structured, non-leaking JSON error handling for MasriNLP FastAPI."""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.app.schemas.responses import ErrorResponse

logger = logging.getLogger("masrinlp.backend")

_WIN_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s\"',;]+")
_POSIX_PATH_RE = re.compile(r"/(?:home|Users|var|tmp|opt)/[^\s\"',;]+")


def sanitize_error_message(raw_msg: str) -> str:
    """Strip local filesystem paths so internal server paths never leak to API clients."""
    cleaned = _WIN_PATH_RE.sub("<local-path>", str(raw_msg))
    cleaned = _POSIX_PATH_RE.sub("<local-path>", cleaned)
    return cleaned.strip()[:300]


class BackendAPIError(Exception):
    """Base application error carrying explicit HTTP status and sanitized error code."""

    def __init__(
        self,
        *,
        error: str,
        message: str,
        status_code: int,
        details: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        super().__init__(message)
        self.error = error
        self.message = sanitize_error_message(message)
        self.status_code = int(status_code)
        self.details = details


def _build_json_error(
    *,
    request: Request,
    error: str,
    message: str,
    status_code: int,
    details: Optional[List[Dict[str, Any]]] = None,
) -> JSONResponse:
    req_id = getattr(request.state, "request_id", None)
    request.state.error_category = error
    payload = ErrorResponse(
        error=error,
        message=sanitize_error_message(message),
        status_code=status_code,
        request_id=req_id,
        details=details,
    )
    return JSONResponse(status_code=status_code, content=payload.model_dump())


def register_exception_handlers(app: FastAPI) -> None:
    """Install sanitized global JSON exception handlers (never exposes tracebacks or paths)."""

    @app.exception_handler(BackendAPIError)
    async def handle_backend_api_error(request: Request, exc: BackendAPIError) -> JSONResponse:
        return _build_json_error(
            request=request,
            error=exc.error,
            message=exc.message,
            status_code=exc.status_code,
            details=exc.details,
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        sanitized_details: List[Dict[str, Any]] = []
        for err in exc.errors():
            sanitized_details.append(
                {
                    "loc": list(err.get("loc", [])),
                    "msg": sanitize_error_message(str(err.get("msg", "Invalid input"))),
                    "type": str(err.get("type", "validation_error")),
                }
            )
        return _build_json_error(
            request=request,
            error="validation_error",
            message="Request validation failed. Check field types, allowed options, and the 2,000-character limit.",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            details=sanitized_details,
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return _build_json_error(
            request=request,
            error="http_error",
            message=str(exc.detail or "HTTP request error"),
            status_code=int(exc.status_code),
        )

    @app.exception_handler(ValueError)
    async def handle_value_error(request: Request, exc: ValueError) -> JSONResponse:
        return _build_json_error(
            request=request,
            error="invalid_request",
            message=str(exc),
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    @app.exception_handler(TypeError)
    async def handle_type_error(request: Request, exc: TypeError) -> JSONResponse:
        return _build_json_error(
            request=request,
            error="invalid_request_type",
            message=str(exc),
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    @app.exception_handler(FileNotFoundError)
    async def handle_missing_artifact(request: Request, exc: FileNotFoundError) -> JSONResponse:
        logger.warning("Model artifact missing during request: %s", sanitize_error_message(str(exc)))
        return _build_json_error(
            request=request,
            error="model_unavailable",
            message="Required local model artifact is unavailable or missing.",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        )

    @app.exception_handler(TimeoutError)
    async def handle_timeout_error(request: Request, exc: TimeoutError) -> JSONResponse:
        return _build_json_error(
            request=request,
            error="server_overloaded",
            message="Server inference queue is busy; please retry shortly.",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        )

    @app.exception_handler(RuntimeError)
    async def handle_runtime_error(request: Request, exc: RuntimeError) -> JSONResponse:
        msg_low = str(exc).lower()
        if "out of memory" in msg_low or "cuda" in msg_low and "memory" in msg_low:
            code = "cuda_out_of_memory"
            http_status = status.HTTP_503_SERVICE_UNAVAILABLE
            public_msg = "GPU memory exhausted during inference. Try `device=cpu` or retry shortly."
        elif "cuda requested" in msg_low or "insufficient free cuda" in msg_low:
            code = "cuda_unavailable"
            http_status = status.HTTP_503_SERVICE_UNAVAILABLE
            public_msg = sanitize_error_message(str(exc))
        else:
            code = "inference_runtime_error"
            http_status = status.HTTP_500_INTERNAL_SERVER_ERROR
            public_msg = "Model inference failed due to an internal runtime condition."
        logger.error("RuntimeError [%s]: %s", code, sanitize_error_message(str(exc)))
        return _build_json_error(
            request=request,
            error=code,
            message=public_msg,
            status_code=http_status,
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_exception(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled backend exception: %s", type(exc).__name__)
        return _build_json_error(
            request=request,
            error="internal_server_error",
            message="An unexpected internal server error occurred.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )
