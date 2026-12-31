# Design Document — every decision, with reasoning

Format per decision: **Decision / Reasoning / Alternatives / Tradeoff**.
Sources cross-referenced in [RESEARCH.md](RESEARCH.md).

![Architecture](architecture.png)

```mermaid
flowchart LR
  C[Clients / MCP clients] --> LB[Ingress / LB]
  LB --> API[FastAPI replicas x3+]
  API --> G[LangGraph agents]
  G --> Q[(Qdrant hybrid)]
  G --> PG[(Postgres checkpoints + memory)]
  G --> TG[ToolGateway] --> MCP[External MCP servers]
  G --> LLM[LLM failover chain]
  API --> OTEL[OTel Collector] --> OBS[Tempo/Loki/Prometheus/Langfuse]
  EV[Eval harness] --> G
```

## 1. Multi-agent vs single-agent
**Decision:** Multi-agent graph with deterministic skeleton; LLM only where
judgment is needed (plan/grade/verify). **Reasoning:** decomposition, parallel
retrieval, independent verification, and per-agent evals; Anthropic data shows
multi-agent wins on parallelizable research but costs ~15x tokens.
**Alternatives:** single pipeline (cheaper, less traceable), supervisor
prebuilt (unmaintained). **Tradeoff:** latency/cost/complexity; simple factoids
pay graph overhead — mitigated by budgets and offline extractive default.

## 2. LangGraph + LangChain split
**Decision:** LangGraph owns state/routing/cycles/checkpoints/interrupts/Store;
LangChain owns chat models, embeddings, retriever, tools, prompts, parsers,
callbacks, splitters; domain logic in plain Python. **Reasoning:** durability
and HITL are hard to hand-roll; LangChain primitives keep providers swappable.
**Alternatives:** hand-rolled orchestration, CrewAI/AutoGen. **Tradeoff:**
framework churn — mitigated by thin graph layer + pinned versions.

## 3. Agent roster & loop bounds
**Decision:** safety → query understanding → planner → retriever fan-out →
grader (rewrite ≤2) → tool agent → generator → verifier (repair ≤1) → memory
writer → responder; recursion_limit, tool/token/cost/time budgets.
**Reasoning:** CRAG/Self-RAG pattern; every loop bounded. **Alternatives:**
unbounded ReAct loop. **Tradeoff:** abstention instead of best-effort answers.

## 4. Query understanding / rewriting
**Decision:** named node: intent, entities, normalization, standalone rewrite
from history, decomposition, multi-query expansion, step-back; HyDE flag OFF.
**Reasoning:** follow-ups and multi-hop fail without it. **Alternatives:**
raw query retrieval, HyDE always-on (hallucinated terms risk). **Tradeoff:**
extra latency; rewrite drift guarded by fidelity evals. Not fine-tuning.

## 5. Hybrid search + RRF
**Decision:** dense + BM25 sparse prefetch, RRF (k=60) fusion in Qdrant.
**Reasoning:** lexical exact-match + semantic recall; RRF needs no score
calibration. **Alternatives:** dense-only, weighted fusion. **Tradeoff:** sparse
index size; BM25 hashing collisions bounded by 2^18 space + IDF.

## 6. Qdrant vs pgvector/Milvus/Weaviate/Chroma
**Decision:** Qdrant (Apache-2.0). **Reasoning:** native hybrid named vectors,
filter-aware HNSW, payload indexes, quantization, clustering, local in-memory
mode for tests. **Alternatives:** pgvector (best if already Postgres, DIY
hybrid), Milvus (scale-first, heavy ops), Weaviate (license split), Chroma
(prototype-grade). **Tradeoff:** another stateful system to operate.

## 7. Embeddings
**Decision:** default BAAI/bge-small-en-v1.5 (384-dim, local); hashing fallback
for CI; bge-large / multilingual-e5-large / OpenAI text-embedding-3-large
configurable; per-family prefixes; model+dim in manifest; dimension mismatch
= hard error, reindex + alias swap. **Reasoning:** real semantic quality
offline, zero-download CI. **Tradeoff:** first-download cost; hashing quality
is a baseline, not a claim.

## 8. Chunking
**Decision:** structure-aware recursive, 512 tokens / 64 overlap, contextual
headers, parent-child (search child, generate from parent), tables/code
intact, deterministic IDs. **Reasoning:** Anthropic contextual-retrieval gains;
parent context without retrieval dilution. **Alternatives:** fixed-size,
semantic chunking (costly, unstable). **Tradeoff:** parent payload size.

## 9. Top-k funnel
**Decision:** chunks not documents; prefetch 50+50 → pool 40 → rerank → 5 per
sub-query → merge/dedupe → cap 10, max 4/doc. **Reasoning:** recall first,
diversity forced, generator context bounded. **Tradeoff:** more retrieval
compute per query; config-driven for tuning.

## 10. Reranking
**Decision:** deterministic score+overlap rerank offline; cross-encoder
optional extra. **Reasoning:** offline guarantee. **Tradeoff:** weaker than
cross-encoder; eval ablation decides.

## 11. Context-window budget
**Decision:** ContextBudget manager, per-model registry, per-agent budgets,
lost-in-the-middle packing, rolling summary, overflow ladder, asserted cap.
**Reasoning:** silent truncation loses citations/safety. **Tradeoff:**
complexity; approximation when tiktoken absent.

## 12. Shared memory
**Decision:** graph state (thread, checkpointed) + long-term Store
(tenant/user/type namespaces), write policy (verified facts only, no
secrets/PII/doc-sourced writes), erasure API. **Reasoning:** cross-thread
continuity without leakage/poisoning. **Tradeoff:** memory in critical path;
recall must be eval'd.

## 13. Checkpointing / recovery / idempotency
**Decision:** SqliteSaver local, AsyncPostgresSaver prod, InMemorySaver tests;
resume via invoke(None), interrupts via Command(resume); idempotency keys from
durable state for tools/ingestion. **Reasoning:** at-least-once node execution
demands idempotent side effects. **Tradeoff:** checkpoint schema migrations
(additive fields only).

## 14. Tools + MCP
**Decision:** own ToolGateway (allowlist, schema, scopes, HITL, audit,
breakers) for built-in LangChain tools and external MCP tools; expose own MCP
server (search/fetch/ask, kb:// resources, prompt) over stdio + streamable
HTTP; hash-pin external tool definitions. **Reasoning:** MCP is an integration
surface, not internal architecture; gateway policy survives adapter churn.
**Tradeoff:** gateway is a choke point to keep fast/simple.

## 15. RBAC + metadata filtering
**Decision:** roles admin/editor/viewer/auditor/service, clearance levels,
principal only from auth, retrieval filter composed in one policy module,
post-retrieval assertion + audit. **Reasoning:** ACL inside retrieval, never
post-filter in prompt. **Tradeoff:** filter complexity in Qdrant queries.

## 16. OpenTelemetry
**Decision:** GenAI semconv spans/metrics, structured JSON logs, redaction
in-app + Collector, tail sampling, content capture opt-in. **Reasoning:**
vendor-neutral; evals assert spans. **Tradeoff:** semconv still Development —
names centralized in one module.

## 17. Eval strategy
**Decision:** deterministic scorers (response/retrieval/tool/span/trajectory/
memory/recovery/RBAC leakage) gating CI; optional DeepEval judge with
calibration; Wilson intervals; paired bootstrap; dataset versioned+hashed.
**Reasoning:** averaged judge scores hide failures. **Tradeoff:** golden set
maintenance; small-n uncertainty stated.

## 18. No-SPOF / HA
**Decision:** prod profile multi-AZ replicas, clustered Qdrant/Postgres/Redis,
provider failover ladder, checkpoint resume; dev profile SPOFs explicit.
**Reasoning:** HA claims must match profile. **Tradeoff:** prod cost/ops.
Remaining SPOFs in HA.md.

## 19. Security
**Decision:** OWASP LLM Top 10 mapping in SECURITY.md; deny-by-default;
secrets from env/manager only. **Tradeoff:** dev keys convenience vs prod
strictness (env-gated).

## 20. Cost/latency budgets
**Decision:** per-run token/cost/time budgets, per-agent context budgets,
cost tracked per run in traces/metrics. **Tradeoff:** abstention under budget
pressure is explicit, not silent.

## Known limitations & future work
Extractive generator quality ceiling; hashing embedder baseline; no cross-encoder
by default; Redis/queue not yet wired into request path; Postgres store path
needs prod verification; golden set 42 synthetic cases; single-region prod
profile. Future: reranker extra, online evals/drift, semantic cache (ACL-safe
keying), multi-region, larger human calibration set.

## 21. Safety, PII/PHI, red teaming
**Decision:** deterministic detector/filter layer (PII/PHI regex+heuristics,
toxicity lexicon, injection taxonomy incl. decoded variants, canary token,
untrusted-content sanitization) + red-team eval gate at zero tolerance.
**Reasoning:** offline, testable, auditable; classifier/Presidio are optional
upgrades. **Alternatives:** LLM-only guardrails (non-deterministic, egress).
**Tradeoff:** pattern layer misses novel/multilingual attacks — defense in
depth (RBAC in retrieval, verifier provenance, tool approval) bounds impact.
