"""Streamable HTTP legacy sessions: a 404 for the current session ID starts a fresh session."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from agents.exceptions import UserError
from agents.mcp import MCPServerStreamableHttp
from agents.mcp._compat import MCP_HTTPX, MCP_V2, MCPError


class RestartingServer:
    """A legacy session server that forgets every session when it restarts."""

    def __init__(self) -> None:
        self.sessions: set[str] = set()
        self.issued = 0
        self.tool_calls: list[str | None] = []
        self.hold_list: asyncio.Event | None = None
        self.list_started = asyncio.Event()

    def restart(self) -> None:
        self.sessions.clear()

    def factory(self, headers=None, timeout=None, auth=None):
        return MCP_HTTPX.AsyncClient(
            transport=MCP_HTTPX.MockTransport(self.handle),
            headers=headers,
            timeout=timeout,
            auth=auth,
        )

    async def handle(self, request: Any) -> Any:
        session_id = request.headers.get("mcp-session-id")
        if request.method != "POST":
            return MCP_HTTPX.Response(405, request=request)
        payload = json.loads(request.content)
        method = payload.get("method")
        if method == "tools/call":
            self.tool_calls.append(session_id)
        if method not in ("server/discover", "initialize") and session_id not in self.sessions:
            error = {"code": -32001, "message": "Session not found"}
            return self.reply(
                request, {"jsonrpc": "2.0", "id": payload.get("id"), "error": error}, 404
            )
        headers = {}
        if method == "server/discover":
            body: dict[str, Any] = {"error": {"code": -32601, "message": "Method not found"}}
        elif method == "initialize":
            self.issued += 1
            new_id = f"session-{self.issued}"
            self.sessions.add(new_id)
            headers["mcp-session-id"] = new_id
            body = {
                "result": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "test", "version": "1"},
                }
            }
        elif method == "notifications/initialized":
            return MCP_HTTPX.Response(202, request=request)
        elif method == "tools/list":
            self.list_started.set()
            if self.hold_list is not None:
                await self.hold_list.wait()
            tool = {"name": "echo", "inputSchema": {"type": "object", "properties": {}}}
            body = {"result": {"tools": [tool]}}
        elif method == "tools/call":
            body = {"result": {"content": [{"type": "text", "text": session_id}], "isError": False}}
        else:
            body = {"error": {"code": -32601, "message": "Unknown method"}}
        return self.reply(
            request, {"jsonrpc": "2.0", "id": payload.get("id"), **body}, 200, headers
        )

    @staticmethod
    def reply(
        request: Any, body: dict[str, Any], status: int, headers: dict[str, str] | None = None
    ):
        return MCP_HTTPX.Response(
            status,
            json=body,
            headers={"content-type": "application/json", **(headers or {})},
            request=request,
        )


def _server(
    backend: RestartingServer, headers: dict[str, str] | None = None
) -> MCPServerStreamableHttp:
    params: Any = {"url": "https://example.test/mcp", "httpx_client_factory": backend.factory}
    if headers is not None:
        params["headers"] = headers
    return MCPServerStreamableHttp(params=params)


@pytest.mark.asyncio
async def test_404_for_current_session_starts_fresh_session_on_next_call():
    backend = RestartingServer()
    async with _server(backend) as server:
        assert (await server.call_tool("echo", {})).content[0].text == "session-1"
        backend.restart()

        # The call that got 404 fails and is not replayed: the server may have acted on it.
        with pytest.raises(MCPError):
            await asyncio.wait_for(server.call_tool("echo", {}), timeout=2)
        assert backend.tool_calls == ["session-1", "session-1"]

        result = await asyncio.wait_for(server.call_tool("echo", {}), timeout=2)
        assert result.content[0].text == "session-2"
        assert server.session_id == "session-2"
        assert [tool.name for tool in await server.list_tools()] == ["echo"]
    assert backend.tool_calls == ["session-1", "session-1", "session-2"]


@pytest.mark.asyncio
async def test_404_renews_session_before_next_list_tools():
    backend = RestartingServer()
    async with _server(backend) as server:
        await server.call_tool("echo", {})
        backend.restart()
        with pytest.raises(MCPError):
            await asyncio.wait_for(server.call_tool("echo", {}), timeout=2)

        assert [tool.name for tool in await asyncio.wait_for(server.list_tools(), timeout=2)] == [
            "echo"
        ]
        assert server.session_id == "session-2"


@pytest.mark.asyncio
async def test_caller_supplied_session_id_is_not_replaced():
    backend = RestartingServer()
    async with _server(backend, headers={"Mcp-Session-Id": "session-1"}) as server:
        await server.call_tool("echo", {})
        backend.restart()
        for _ in range(2):
            with pytest.raises(MCPError):
                await asyncio.wait_for(server.call_tool("echo", {}), timeout=2)
    assert backend.issued == 1


@pytest.mark.asyncio
@pytest.mark.skipif(not MCP_V2, reason="MCP v1 serializes requests on one session")
async def test_expired_session_is_not_renewed_while_an_operation_is_in_flight():
    backend = RestartingServer()
    async with _server(backend) as server:
        backend.hold_list = asyncio.Event()
        pending = asyncio.create_task(server.list_tools())
        await asyncio.wait_for(backend.list_started.wait(), timeout=2)

        # The server forgets the session while the tool listing is still running.
        backend.restart()
        with pytest.raises(MCPError):
            await asyncio.wait_for(server.call_tool("echo", {}), timeout=2)
        with pytest.raises(UserError, match="in flight"):
            await server.call_tool("echo", {})

        backend.hold_list.set()
        assert [tool.name for tool in await asyncio.wait_for(pending, timeout=2)] == ["echo"]
        result = await asyncio.wait_for(server.call_tool("echo", {}), timeout=2)
        assert result.content[0].text == "session-2"
