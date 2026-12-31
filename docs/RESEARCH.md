# Research summary (2026-12-30)

Full report with inline citations was produced before building; key findings
that shaped this repo, with primary sources:

- **LangGraph custom StateGraph** over supervisor/hand-rolled: typed state,
  Send fan-out, interrupts, checkpointers (docs.langchain.com/oss/python/
  langgraph/checkpointers, .../use-graph-api, .../langchain/human-in-the-loop).
  langgraph-supervisor and langchain-mcp-adapters are unmaintained/archived —
  pin versions, hide MCP behind own gateway.
- **Qdrant hybrid**: named dense+sparse vectors, Modifier.IDF, prefetch + RRF
  (qdrant.tech/course/beginners/module-3/hybrid-search-in-qdrant). pgvector /
  Milvus / Weaviate / Chroma compared in DESIGN.md §6.
- **Contextual retrieval + rerank** measurably cut retrieval failure
  (Anthropic, summarized in secondary sources) — replicate on own golden set.
- **OTel GenAI semconv still Development**: pin + centralize attribute names;
  content capture opt-in; Collector redact → tail-sample → batch.
- **MCP**: official Python SDK (FastMCP v1 → MCPServer v2), stdio +
  streamable HTTP, OAuth resource-server model for HTTP, OWASP MCP cheat
  sheet controls (hash-pinning, least privilege, HITL, untrusted results):
  cheatsheetseries.owasp.org/cheatsheets/MCP_Security_Cheat_Sheet.html,
  py.sdk.modelcontextprotocol.io.
- **Evals**: DeepEval (Apache-2.0, pytest gates) + deterministic in-repo
  checks; RAGAS definitions differ from DeepEval — don't compare across libs
  (deepeval.com/docs/metrics-ragas). Judge calibration: kappa, false-pass
  rate, bias tests, pinned judge.
- **Security**: OWASP FastAPI + LLM Top 10 cheat sheets
  (cheatsheetseries.owasp.org/cheatsheets/FastAPI_Security_Cheat_Sheet.html).
- **HA**: K8s probes/PDB/HPA, Qdrant clustering RF, Postgres PITR — secondary
  sources cross-checked; verify at deploy time.

Caveats: fast-moving APIs (LangGraph/LangChain 1.x, MCP 2.x, OTel GenAI)
must be re-pinned at implementation; vendor benchmarks validated on the
repo's own golden set, not trusted as-is.
