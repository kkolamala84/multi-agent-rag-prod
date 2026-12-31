"""Own MCP server (official mcp SDK; FastMCP in v1, MCPServer in v2).

Exposes search_documents / fetch_chunk / ask_rag tools, kb:// resources and a
citation-grounding prompt. Same service layer, ACL and audit path as REST —
MCP is another transport, not a backdoor. Read-only by default.
Transports: stdio (local) and streamable HTTP (remote).
"""
from __future__ import annotations

import json
import os

try:  # mcp >= 2
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # mcp < 2
    from mcp.server.fastmcp import FastMCP as _Server

from .config import load_settings
from .service import RAGService

_service: RAGService | None = None


def get_service() -> RAGService:
    global _service
    if _service is None:
        _service = RAGService(load_settings())
        corpus = os.environ.get("MARAG_CORPUS_DIR", "data/docs")
        if os.path.isdir(corpus):
            _service.ingest_dir(corpus)
    return _service


def _mcp_principal(svc):
    """Principal from server config only (MARAG_MCP_PRINCIPAL_JSON); default
    is a least-privilege viewer. HTTP transport must sit behind auth that
    sets this per deployment; tenant is never a tool argument."""
    from .policy import Principal
    raw = os.environ.get("MARAG_MCP_PRINCIPAL_JSON", "")
    if raw:
        d = json.loads(raw)
        return Principal(d["user_id"], d["tenant_id"], d.get("roles", ["viewer"]),
                         d.get("groups", []), d.get("clearance", "internal"))
    return Principal("mcp-client", "tenant-a", ["viewer"], ["eng"], "internal")


def build_mcp_server(service: RAGService | None = None):
    svc = service or get_service()
    mcp = _Server("multi-agent-rag")

    principal = _mcp_principal(svc)

    @mcp.tool()
    def search_documents(query: str, top_k: int = 5) -> str:
        """Hybrid search; tenant/ACL from server-configured principal only."""
        gateway = svc.gateway_for(principal.tenant_id, principal.user_id,
                                  principal.groups, principal=principal)
        result = gateway.call("search_documents", {"query": query, "top_k": top_k},
                              tenant_id=principal.tenant_id,
                              user_id=principal.user_id, scopes={"tools:read"})
        return result.output if result.ok else json.dumps({"error": result.error})

    @mcp.tool()
    def fetch_chunk(chunk_id: str) -> str:
        """Fetch one chunk by ID if accessible to the principal."""
        gateway = svc.gateway_for(principal.tenant_id, principal.user_id,
                                  principal.groups, principal=principal)
        result = gateway.call("fetch_chunk", {"chunk_id": chunk_id},
                              tenant_id=principal.tenant_id,
                              user_id=principal.user_id, scopes={"tools:read"})
        return result.output if result.ok else json.dumps({"error": result.error})

    @mcp.tool()
    def ask_rag(question: str) -> str:
        """Ask the multi-agent RAG system; returns a cited answer or abstention."""
        result = svc.ask(question, principal=principal)
        return json.dumps({"answer": result["answer"], "citations": result["citations"],
                           "abstained": result["abstained"],
                           "safety_action": result["safety_action"]})

    @mcp.resource("kb://collections")
    def collections() -> str:
        """Knowledge-base collections and document registry."""
        from .ingestion import registry
        docs = {k: v for k, v in registry().items()
                if v.get("tenant_id") == principal.tenant_id}
        return json.dumps({"collection": svc.settings.collection, "documents": docs})

    @mcp.prompt()
    def answer_with_citations(question: str) -> str:
        """Citation-grounding prompt template."""
        return (f"Answer using only retrieved documents. Cite every claim as "
                f"[doc-id:chunk]. If unsupported, abstain.\n\nQuestion: {question}")

    return mcp


def main() -> None:
    transport = os.environ.get("MARAG_MCP_TRANSPORT", "stdio")
    server = build_mcp_server()
    if transport == "streamable-http":
        server.run(transport="streamable-http")
    else:
        server.run(transport="stdio")


if __name__ == "__main__":
    main()
