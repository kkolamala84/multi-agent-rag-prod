# multi-agent-rag-prod

Production-grade multi-agent RAG: **LangChain + LangGraph** orchestration,
**Qdrant** hybrid search (dense + BM25 sparse, RRF), **RBAC + metadata
filtering**, **tools + MCP** (consume and expose), **OpenTelemetry**
traces/metrics/logs, checkpoint recovery, shared memory, and an eval harness
that verifies response, retrieval, tools, spans, trajectory, memory, recovery
and RBAC leakage — not just the final answer.

Runs **fully offline by default** (no API keys): extractive grounded generator
+ deterministic hashing embeddings for CI; BAAI/bge-small-en-v1.5 local
embeddings and OpenAI-compatible LLMs are config switches.

![Architecture](docs/architecture.png)

```mermaid
flowchart LR
  C[Clients / MCP clients] --> LB[Ingress / LB]
  LB --> API[FastAPI replicas x3+<br/>RBAC auth, rate limit, SSE]
  API --> G[LangGraph agents<br/>safety → query understanding → planner<br/>retriever fan-out → grader → tool agent<br/>generator → verifier → memory writer]
  G --> Q[(Qdrant hybrid<br/>dense + BM25, RRF)]
  G --> PG[(Postgres HA<br/>checkpoints + memory store)]
  G --> TG[ToolGateway]
  TG --> MCP[External MCP servers<br/>allowlisted, hash-pinned]
  G --> LLM[LLM providers<br/>primary → secondary → extractive → abstain]
  API --> OTEL[OTel Collector x2<br/>redact → tail-sample]
  OTEL --> OBS[Tempo / Loki / Prometheus / Langfuse]
  EV[Eval harness<br/>golden set + gates] --> G
```

**100% self-hosted observability** — traces go only to the local OpenTelemetry Collector → Grafana Tempo/Grafana or local files; no cloud tools, works air-gapped except optional model downloads.

## Quickstart (offline, <5 commands)

```bash
make install
make test
make eval
MARAG_EMBEDDING_PROVIDER=hashing .venv/bin/marag ask "What does the A1C test reflect?"
make serve   # API on :8000, dev keys below
make allure  # Allure HTML report from the latest eval run -> allure-report/index.html
```

Docker dev stack (API + Qdrant + Postgres + Redis + OTel Collector):

```bash
docker compose up --build
curl -s localhost:8000/healthz
```

## RBAC demo (dev keys only — never use in prod)

| Key | Principal | Sees |
|---|---|---|
| `dev-admin-key` | admin, tenant-a, restricted | everything in tenant-a |
| `dev-editor-key` | editor, tenant-a, confidential, groups=[eng] | ingest + query, not restricted/hr |
| `dev-viewer-key` | viewer, tenant-a, internal, groups=[eng] | query only, public/internal eng docs |
| `dev-auditor-key` | auditor, tenant-a | audit log only |
| `dev-service-key` | service (MCP/tools), tenant-a | query + tools |
| `dev-tenant-b-key` | viewer, tenant-b | tenant-b docs only |

```bash
# seed corpus + multi-tenant/classification demo docs
MARAG_EMBEDDING_PROVIDER=hashing .venv/bin/marag seed
make serve &
# viewer: salary band is confidential/hr -> abstains, no leakage
curl -s localhost:8000/v1/chat -H "Authorization: Bearer dev-viewer-key" \
  -H 'Content-Type: application/json' \
  -d '{"question":"What is the salary band for senior engineers?"}'
# admin: same question -> cited answer
curl -s localhost:8000/v1/chat -H "Authorization: Bearer dev-admin-key" \
  -H 'Content-Type: application/json' \
  -d '{"question":"What is the salary band for senior engineers?"}'
# metadata filter (intersected with RBAC, never replaces it)
curl -s localhost:8000/v1/chat -H "Authorization: Bearer dev-viewer-key" \
  -H 'Content-Type: application/json' \
  -d '{"question":"How many days of annual leave?","metadata_filters":{"doc_type":["policy"]}}'
# auditor reads authz audit log
curl -s localhost:8000/v1/audit -H "Authorization: Bearer dev-auditor-key"
```

Identity comes only from auth. Putting `tenant_id`/`user_id`/`roles` in the
request body is rejected (422). See [docs/SECURITY.md](docs/SECURITY.md).

## Embeddings & chunking (explicit choices)

- **Embeddings:** default `BAAI/bge-small-en-v1.5` (384-dim, sentence-transformers
  extra, local/offline after first download). `MARAG_EMBEDDING_PROVIDER=hashing`
  = zero-download deterministic fallback for CI/tests.
  Prod options: `BAAI/bge-large-en-v1.5`, `intfloat/multilingual-e5-large`
  (self-hosted), OpenAI `text-embedding-3-large` (API). Query/passage prefixes
  handled per family (bge instruction, e5 `query:`/`passage:`). Model + dim are
  recorded in the index manifest; dimension mismatch against an existing
  collection is a hard error — changing model requires reindex + alias swap.
- **Chunking:** structure-aware recursive splitting (headings → sections →
  paragraphs → sentences), target **512 tokens, 64-token overlap**, contextual
  header (doc title + section) prepended before embedding, **parent-child**
  (search child chunks, expand parent section for generation), tables/code
  kept intact where detectable, deterministic chunk IDs
  (hash of tenant+doc+section+text). Token counting via tiktoken if available,
  else whitespace approximation.

## Retrieval top-k (chunks, not documents)

Per sub-query: dense prefetch top-50 + sparse prefetch top-50 → RRF fusion →
candidate pool 40 → rerank → **top-5 chunks**. Across sub-queries: merge,
dedupe by chunk_id, cap **10 chunks** to the generator, **max 4 per document**
for diversity. All config-driven (`MARAG_RETRIEVAL_*`), recorded in traces and
eval manifest. Evals report recall@5/@10 and distinct-doc coverage.

## Docs

- [docs/DESIGN.md](docs/DESIGN.md) — every decision with reasoning/alternatives/tradeoffs
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — agents, LangChain vs LangGraph split, diagrams
- [docs/EVALS.md](docs/EVALS.md) — scorers, gates, ablation (hashing vs bge-small)
- [docs/OBSERVABILITY.md](docs/OBSERVABILITY.md) — spans, metrics, logs, redaction
- [docs/SECURITY.md](docs/SECURITY.md) — RBAC matrix, OWASP LLM Top 10 mapping
- [docs/HA.md](docs/HA.md) — no-SPOF design, profiles, remaining SPOFs, RTO/RPO
- [docs/RESEARCH.md](docs/RESEARCH.md) — research findings + sources

## License

Apache-2.0
