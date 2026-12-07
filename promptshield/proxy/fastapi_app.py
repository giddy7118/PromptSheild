"""FastAPI reverse proxy adapter for PromptShield (install with `pip install -e ".[server]"`)."""

from __future__ import annotations

from typing import Any, Optional

from promptshield.pipeline import SecurityPipeline
from promptshield.proxy.core import (
    ProxyEngine,
    UpstreamCaller,
    UpstreamStreamCaller,
    resolve_default_policy,
)
from promptshield.proxy.dashboard import DASHBOARD_HTML

try:
    from fastapi import FastAPI, Request
    from fastapi.responses import HTMLResponse, JSONResponse, Response

    _FASTAPI_IMPORT_ERROR: Optional[ImportError] = None
except ImportError as exc:
    FastAPI = Any  # type: ignore[assignment,misc]
    Request = Any  # type: ignore[assignment,misc]
    HTMLResponse = Any  # type: ignore[assignment,misc]
    JSONResponse = Any  # type: ignore[assignment,misc]
    Response = Any  # type: ignore[assignment,misc]
    _FASTAPI_IMPORT_ERROR = exc


def create_fastapi_app(
    policy_path: Optional[str] = None,
    *,
    upstream_url: Optional[str] = None,
    upstream_caller: Optional[UpstreamCaller] = None,
    upstream_stream_caller: Optional[UpstreamStreamCaller] = None,
    trust_actor_headers: bool = False,
) -> Any:
    """Create a FastAPI application exposing PromptShield proxy, dashboard & sidecar endpoints."""
    if _FASTAPI_IMPORT_ERROR is not None:
        raise ImportError(
            "FastAPI dependencies are not installed. Install them with: "
            "pip install -e '.[server]' (or use promptshield.proxy.aiohttp_app)."
        ) from _FASTAPI_IMPORT_ERROR

    resolved_policy = resolve_default_policy(policy_path)
    pipeline = SecurityPipeline(resolved_policy)
    engine = ProxyEngine(
        pipeline,
        upstream_url=upstream_url,
        upstream_caller=upstream_caller,
        upstream_stream_caller=upstream_stream_caller,
        trust_actor_headers=trust_actor_headers,
    )

    app = FastAPI(title="PromptShield LLM Security Gateway", version="0.1.0")

    async def _read_json(request: Request) -> Optional[dict[str, Any]]:
        try:
            data = await request.json()
        except Exception:
            return None
        return data if isinstance(data, dict) else None

    def _peer_ip(request: Request) -> Optional[str]:
        return request.client.host if request.client else None

    @app.get("/", response_class=HTMLResponse)
    async def dashboard() -> HTMLResponse:
        return HTMLResponse(content=DASHBOARD_HTML)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "service": "promptshield"}

    @app.get("/metrics")
    async def metrics() -> dict[str, Any]:
        return pipeline.get_metrics()

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        body = await _read_json(request)
        if body is None:
            return JSONResponse(
                status_code=400,
                content={"error": {"type": "invalid_request_error", "message": "Invalid JSON body"}},
            )
        if body.get("stream") is True:
            status, sse_bytes, err_payload = await engine.handle_chat_completions_stream(
                body, dict(request.headers), peer_ip=_peer_ip(request)
            )
            if err_payload is not None or sse_bytes is None:
                return JSONResponse(status_code=status, content=err_payload or {})
            return Response(
                content=sse_bytes,
                status_code=status,
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache"},
            )
        status, payload = await engine.handle_chat_completions(
            body, dict(request.headers), peer_ip=_peer_ip(request)
        )
        return JSONResponse(status_code=status, content=payload)

    @app.post("/v1/guard/input")
    async def guard_input(request: Request) -> JSONResponse:
        body = await _read_json(request)
        if body is None:
            return JSONResponse(
                status_code=400,
                content={"error": {"type": "invalid_request_error", "message": "Invalid JSON body"}},
            )
        status, payload = await engine.handle_guard_input(
            body, dict(request.headers), peer_ip=_peer_ip(request)
        )
        return JSONResponse(status_code=status, content=payload)

    @app.post("/v1/guard/indirect")
    async def guard_indirect(request: Request) -> JSONResponse:
        body = await _read_json(request)
        if body is None:
            return JSONResponse(
                status_code=400,
                content={"error": {"type": "invalid_request_error", "message": "Invalid JSON body"}},
            )
        status, payload = await engine.handle_guard_indirect(body)
        return JSONResponse(status_code=status, content=payload)

    @app.post("/v1/guard/output")
    async def guard_output(request: Request) -> JSONResponse:
        body = await _read_json(request)
        if body is None:
            return JSONResponse(
                status_code=400,
                content={"error": {"type": "invalid_request_error", "message": "Invalid JSON body"}},
            )
        status, payload = await engine.handle_guard_output(body)
        return JSONResponse(status_code=status, content=payload)

    @app.post("/v1/guard/tool")
    async def guard_tool(request: Request) -> JSONResponse:
        body = await _read_json(request)
        if body is None:
            return JSONResponse(
                status_code=400,
                content={"error": {"type": "invalid_request_error", "message": "Invalid JSON body"}},
            )
        status, payload = await engine.handle_guard_tool(body)
        return JSONResponse(status_code=status, content=payload)

    @app.post("/v1/demo/simulate")
    async def demo_simulate(request: Request) -> JSONResponse:
        body = await _read_json(request)
        if body is None:
            return JSONResponse(
                status_code=400,
                content={"error": {"type": "invalid_request_error", "message": "Invalid JSON body"}},
            )
        status, payload = await engine.handle_demo_simulate(body)
        return JSONResponse(status_code=status, content=payload)

    return app


try:
    app = create_fastapi_app()
except ImportError:
    app = None
