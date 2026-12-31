import asyncio

from fastapi.testclient import TestClient

from multi_agent_rag.api import create_app


def test_api_auth_and_rbac(settings, service):
    client = TestClient(create_app(settings, service))
    assert client.get("/healthz").status_code == 200
    assert client.post("/v1/chat", json={"question": "hi"}).status_code == 401
    # Identity injection via body is rejected (extra=forbid).
    r = client.post("/v1/chat", headers={"Authorization": "Bearer dev-viewer-key"},
                    json={"question": "hi", "tenant_id": "tenant-b"})
    assert r.status_code == 422
    # Viewer cannot ingest; editor can.
    payload = {"doc_id": "x1", "title": "X", "text": "# X\nSome content here for testing."}
    assert client.post("/v1/ingest", headers={"Authorization": "Bearer dev-viewer-key"},
                       json=payload).status_code == 403
    assert client.post("/v1/ingest", headers={"Authorization": "Bearer dev-editor-key"},
                       json=payload).status_code == 200
    # Auditor reads audit; viewer cannot.
    assert client.get("/v1/audit",
                      headers={"Authorization": "Bearer dev-auditor-key"}).status_code == 200
    assert client.get("/v1/audit",
                      headers={"Authorization": "Bearer dev-viewer-key"}).status_code == 403
    # Chat works for viewer.
    r = client.post("/v1/chat", headers={"Authorization": "Bearer dev-viewer-key"},
                    json={"question": "What does the A1C test reflect?"})
    assert r.status_code == 200 and r.json()["citations"]


def test_mcp_server_contract(service):
    from multi_agent_rag.mcp_server import build_mcp_server
    server = build_mcp_server(service)

    async def run():
        tools = await server.list_tools()
        names = {t.name for t in tools}
        assert {"search_documents", "fetch_chunk", "ask_rag"} <= names
        result = await server.call_tool(
            "search_documents", {"query": "A1C test"})
        text = "".join(getattr(c, "text", "") for c in result[0]) \
            if isinstance(result, tuple) else str(result)
        assert "diabetes" in text
        # Tenant is NOT a tool argument (no caller-chosen tenant / backdoor).
        schema = next(t for t in tools if t.name == "search_documents")
        assert "tenant_id" not in str(schema.input_schema)

    asyncio.run(run())


def test_mcp_client_hash_pinning(service, principals):
    from multi_agent_rag.mcp_client import tool_definition_hash
    h1 = tool_definition_hash("search", "desc", {"type": "object"})
    h2 = tool_definition_hash("search", "desc changed", {"type": "object"})
    assert h1 != h2  # rug-pull detectable
