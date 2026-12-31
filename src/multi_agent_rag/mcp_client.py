"""MCP client: consume allowlisted external MCP servers through ToolGateway.

Controls (OWASP MCP cheat sheet): explicit allowlist config, hash-pinned tool
definitions (rug-pull detection), per-server circuit breaker in the gateway,
tool results treated as untrusted data, least-privilege scopes.
"""
from __future__ import annotations

import asyncio
import hashlib
import json

from pydantic import BaseModel, ConfigDict, create_model

from .tools import ToolGateway, ToolSpec


def tool_definition_hash(name: str, description: str, schema: dict) -> str:
    payload = json.dumps({"name": name, "description": description, "schema": schema},
                         sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _schema_to_model(name: str, schema: dict) -> type[BaseModel]:
    """Build a permissive-but-bounded args model from a JSON schema."""
    fields = {}
    type_map = {"string": str, "integer": int, "number": float, "boolean": bool,
                "array": list, "object": dict}
    required = set(schema.get("required", []))
    for prop, spec in (schema.get("properties") or {}).items():
        py_type = type_map.get(spec.get("type", "string"), str)
        fields[prop] = (py_type, ...) if prop in required else (py_type | None, None)
    model = create_model(f"{name}_args", __config__=ConfigDict(extra="forbid"), **fields)
    return model


async def discover_mcp_tools(server_config: dict) -> list[dict]:
    """List tools from an allowlisted MCP server (stdio or streamable HTTP)."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    transport = server_config.get("transport", "stdio")
    if transport == "stdio":
        params = StdioServerParameters(command=server_config["command"],
                                       args=server_config.get("args", []),
                                       env=server_config.get("env"))
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = await session.list_tools()
                return [{"name": t.name, "description": t.description or "",
                         "schema": t.inputSchema} for t in tools.tools]
    from mcp.client.streamable_http import streamable_http_client
    async with streamable_http_client(server_config["url"]) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            return [{"name": t.name, "description": t.description or "",
                     "schema": t.inputSchema} for t in tools.tools]


async def call_mcp_tool(server_config: dict, tool_name: str, args: dict) -> str:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    if server_config.get("transport", "stdio") == "stdio":
        params = StdioServerParameters(command=server_config["command"],
                                       args=server_config.get("args", []),
                                       env=server_config.get("env"))
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, args)
                return "".join(getattr(c, "text", "") for c in result.content)
    from mcp.client.streamable_http import streamable_http_client
    async with streamable_http_client(server_config["url"]) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, args)
            return "".join(getattr(c, "text", "") for c in result.content)


def register_mcp_server(gateway: ToolGateway, server_config: dict,
                        pinned_hashes: dict[str, str] | None = None) -> list[str]:
    """Discover + register an allowlisted MCP server's tools in the gateway.
    Tools whose definition hash differs from the pin are refused (rug pull)."""
    pinned_hashes = pinned_hashes or {}
    discovered = asyncio.run(discover_mcp_tools(server_config))
    registered = []
    for tool in discovered:
        digest = tool_definition_hash(tool["name"], tool["description"], tool["schema"])
        pin = pinned_hashes.get(tool["name"])
        if pin and pin != digest:
            continue  # definition changed after approval — refuse
        name = tool["name"]

        def make_fn(cfg=server_config, tool_name=name):
            return lambda **kw: asyncio.run(call_mcp_tool(
                cfg, tool_name, {k: v for k, v in kw.items() if v is not None}))

        gateway.register(ToolSpec(
            name=name, description=tool["description"],
            args_schema=_schema_to_model(name, tool["schema"]), fn=make_fn(),
            scopes={"read"}, sensitive=bool(server_config.get("sensitive", False)),
            source=f"mcp:{server_config.get('name', 'external')}"))
        registered.append(name)
    return registered
