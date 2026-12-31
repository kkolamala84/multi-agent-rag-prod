# ADR-0001: LangGraph + LangChain + Qdrant + MCP gateway

Status: accepted (2026-12-30). Context: production multi-agent RAG with
checkpoint recovery, hybrid search, tools/MCP, RBAC, OTel, eval gates.
Decision: custom LangGraph StateGraph; LangChain primitives; Qdrant hybrid
dense+BM25 RRF; own ToolGateway for built-in + MCP tools; own MCP server.
Consequences: framework pinning discipline required; Qdrant is an extra
stateful system; gateway policy is the single enforcement point.
Alternatives rejected: hand-rolled orchestration (reimplement durability),
langgraph-supervisor (unmaintained), pgvector (DIY hybrid), Chroma (not prod).
