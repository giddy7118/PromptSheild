"""AIOHTTP reverse proxy adapter for PromptShield (runs with standard aiohttp)."""

from __future__ import annotations

import os
from typing import Optional

from aiohttp import web

from promptshield.pipeline import SecurityPipeline
from promptshield.proxy.core import (
    ProxyEngine,
    UpstreamCaller,
    UpstreamStreamCaller,
    resolve_default_policy,
)
from promptshield.proxy.dashboard import DASHBOARD_HTML


def create_aiohttp_app(
    policy_path: Optional[str] = None,
    *,
    upstream_url: Optional[str] = None,
    upstream_caller: Optional[UpstreamCaller] = None,
    upstream_stream_caller: Optional[UpstreamStreamCaller] = None,
    trust_actor_headers: bool = False,
) -> web.Application:
    """Create an aiohttp web Application exposing PromptShield proxy, dashboard & sidecar endpoints."""
    resolved_policy = resolve_default_policy(policy_path)
    pipeline = SecurityPipeline(resolved_policy)
    engine = ProxyEngine(
        pipeline,
        upstream_url=upstream_url,
        upstream_caller=upstream_caller,
        upstream_stream_caller=upstream_stream_caller,
        trust_actor_headers=trust_actor_headers,
    )

    app = web.Application()

    async def _read_json(request: web.Request) -> dict | None:
        try:
            data = await request.json()
        except Exception:
            return None
        return data if isinstance(data, dict) else None

    async def dashboard(_request: web.Request) -> web.Response:
        return web.Response(text=DASHBOARD_HTML, content_type="text/html")

    async def health(_request: web.Request) -> web.Response:
        return web.json_response({"status": "ok", "service": "promptshield"})

    async def metrics(_request: web.Request) -> web.Response:
        return web.json_response(pipeline.get_metrics())

    async def chat_completions(request: web.Request) -> web.StreamResponse:
        body = await _read_json(request)
        if body is None:
            return web.json_response(
                {"error": {"type": "invalid_request_error", "message": "Invalid JSON body"}},
                status=400,
            )
        if body.get("stream") is True:
            status, sse_bytes, err_payload = await engine.handle_chat_completions_stream(
                body, dict(request.headers), peer_ip=request.remote
            )
            if err_payload is not None or sse_bytes is None:
                return web.json_response(err_payload or {}, status=status)
            return web.Response(
                body=sse_bytes,
                status=status,
                content_type="text/event-stream",
                headers={"Cache-Control": "no-cache"},
            )
        status, payload = await engine.handle_chat_completions(
            body, dict(request.headers), peer_ip=request.remote
        )
        return web.json_response(payload, status=status)

    async def guard_input(request: web.Request) -> web.Response:
        body = await _read_json(request)
        if body is None:
            return web.json_response(
                {"error": {"type": "invalid_request_error", "message": "Invalid JSON body"}},
                status=400,
            )
        status, payload = await engine.handle_guard_input(
            body, dict(request.headers), peer_ip=request.remote
        )
        return web.json_response(payload, status=status)

    async def guard_indirect(request: web.Request) -> web.Response:
        body = await _read_json(request)
        if body is None:
            return web.json_response(
                {"error": {"type": "invalid_request_error", "message": "Invalid JSON body"}},
                status=400,
            )
        status, payload = await engine.handle_guard_indirect(body)
        return web.json_response(payload, status=status)

    async def guard_output(request: web.Request) -> web.Response:
        body = await _read_json(request)
        if body is None:
            return web.json_response(
                {"error": {"type": "invalid_request_error", "message": "Invalid JSON body"}},
                status=400,
            )
        status, payload = await engine.handle_guard_output(body)
        return web.json_response(payload, status=status)

    async def guard_tool(request: web.Request) -> web.Response:
        body = await _read_json(request)
        if body is None:
            return web.json_response(
                {"error": {"type": "invalid_request_error", "message": "Invalid JSON body"}},
                status=400,
            )
        status, payload = await engine.handle_guard_tool(body)
        return web.json_response(payload, status=status)

    async def demo_simulate(request: web.Request) -> web.Response:
        body = await _read_json(request)
        if body is None:
            return web.json_response(
                {"error": {"type": "invalid_request_error", "message": "Invalid JSON body"}},
                status=400,
            )
        status, payload = await engine.handle_demo_simulate(body)
        return web.json_response(payload, status=status)

    app.router.add_get("/", dashboard)
    app.router.add_get("/health", health)
    app.router.add_get("/metrics", metrics)
    app.router.add_post("/v1/chat/completions", chat_completions)
    app.router.add_post("/v1/guard/input", guard_input)
    app.router.add_post("/v1/guard/indirect", guard_indirect)
    app.router.add_post("/v1/guard/output", guard_output)
    app.router.add_post("/v1/guard/tool", guard_tool)
    app.router.add_post("/v1/demo/simulate", demo_simulate)

    return app


if __name__ == "__main__":
    default_host = "0.0.0.0" if (os.environ.get("PORT") or os.environ.get("RENDER")) else "127.0.0.1"
    host = os.environ.get("PROMPTSHIELD_HOST", default_host)
    port = int(os.environ.get("PORT") or os.environ.get("PROMPTSHIELD_PORT") or "8080")
    web.run_app(create_aiohttp_app(), host=host, port=port)
