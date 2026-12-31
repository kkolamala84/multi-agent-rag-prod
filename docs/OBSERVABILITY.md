# Observability

OpenTelemetry everywhere; GenAI semantic-convention attribute names are
centralized in `telemetry.py` (upstream semconv is still Development).

## Spans

`invoke_agent multi-agent-rag` → `invoke_agent safety_guard`,
`query_understanding`, `plan planner`, `invoke_agent retriever` (per
sub-query), `retrieval` → `embeddings <model>`, `invoke_agent
retrieval_grader`, `execute_tool <tool>`, `invoke_agent generator` → `chat
<model>`, `invoke_agent verifier`, `memory.read/write`, `context.pack`.
Attributes: `gen_ai.operation.name`, provider/model, agent name, conversation
id, tool name/call id, token usage, `rag.*` (scores, doc/chunk IDs, citations,
abstained, safety action, budgets, prompt version/hash), `context.*` budget
attributes. Content capture is opt-in (`MARAG_CAPTURE_CONTENT=true`); default
is hashes + lengths. Redaction runs in-app and again in the Collector.

## Metrics

Request count/latency, token usage, cost USD, abstention rate, retrieval best
score, tool errors, checkpoint resumes. Low-cardinality labels only.

## Logs

Structured JSON, correlated `trace_id`/`span_id`, redaction filter for
secrets/PII patterns. Audit events (authz allow/deny, filter injection,
post-retrieval drops) via `AuditLog`, readable by auditor role at `/v1/audit`.

## Pipeline

SDK → OTel Collector (memory limiter → redaction → tail sampling: 100%
errors/slow, 10% baseline → batch) → Tempo/Grafana and/or Langfuse.
`docker compose --profile observability up` adds Grafana + Tempo.
Telemetry loss must never block requests (batch + drop policy).

## 100% self-hosted tracing (no cloud tools)
Defaults point only at the local OpenTelemetry Collector
(`http://localhost:4318/v1/traces`, gRPC 4317 in compose). Collector fans
out to self-hosted Grafana Tempo + Grafana (compose profile
`observability`) and/or a local file exporter. Without compose, dev default
is console/in-memory — no network egress. Eval runs write
`results/runs/<run_id>/traces.jsonl` + SQLite index under `results/`.
Optional self-hosted Langfuse compose profile may be added by the operator;
no LangSmith/Confident/cloud OTLP endpoints appear in defaults or examples.
Works air-gapped except optional model downloads (embedding/LLM weights).

Retention/rotation: rotate `results/` run records by age (e.g. keep 90 days
of manifests, 30 days of traces.jsonl); Tempo retention via compactor
`block_retention`; audit logs ship to append-only local/WORM storage in prod.
Query traces: Grafana → Explore → Tempo (TraceQL, e.g.
`{ .rag.safety_action = "blocked_injection" }`), or CLI:
`marag traces results/runs/<run_id>/traces.jsonl` (span tree summary).

## Span catalog (verified against code)
| Span | Parent | Key attributes |
|---|---|---|
| `invoke_agent multi-agent-rag` | root | gen_ai.operation.name, rag.tenant.hash, rag.thread_id |
| `invoke_agent safety_guard` | root | rag.safety_action |
| `query_understanding` | root | prompt_version, hashed queries, intent |
| `plan planner` | root | gen_ai.operation.name=plan, rag.intent |
| `invoke_agent retriever` (per sub-query) | root | rag.sub_query.hash |
| `retrieval` | retriever | gen_ai.retrieval.top_k, rag.tenant.hash, scores |
| `embeddings <model>` | retrieval | gen_ai.operation.name=embeddings |
| `invoke_agent retrieval_grader` | root | rag.grade.verdict, rag.best_score |
| `invoke_agent tool_agent` | root | tool count |
| `execute_tool <name>` | tool_agent | gen_ai.tool.name, args hash, scope |
| `context.pack` | generator | context.tokens.used/budget/truncated_items/summary_used |
| `invoke_agent generator` | root | prompt_version, context budget |
| `chat <model>` | generator | gen_ai.provider.name, request/response model, usage tokens, cost |
| `invoke_agent verifier` | root | rag.verify.groundedness, invalid citations |
| `memory.read` / `memory.write` | root | namespace hash, items |
| `ingest` | root (ingest path) | rag.doc_id, rag.source |

GenAI semconv names are centralized in `telemetry.py` (semconv is still
Development upstream; one-module change on rename).

## Metric catalog
`requests`, `latency` (histogram), `tokens`, `cost`, `abstentions`,
`tool_errors`, `checkpoint_resumes`, `retrieval_score` — recorded via
`record_metric` in telemetry.py; labels: tenant hash, intent, safety action,
model. Alert thresholds (starting points): error rate >2%/10m, p95 latency
>5s, abstention rate +20pts vs baseline, tool error rate >5%, any RBAC
leakage audit event = page immediately.

## Structured logs
JSON lines: timestamp, level, message, request_id, thread_id, run_id,
trace_id, span_id, tenant hash, principal hash, safety_action. Redaction
filter strips secrets/PII patterns; content capture opt-in
(`MARAG_CAPTURE_CONTENT`, default off — hashes + lengths only).

## Traceability / lineage chain
document (doc_id, ACL, source, created_at) → chunk (deterministic chunk_id,
section, parent) → retrieval span (scores, filter) → citation `[doc:chunk]`
in answer → eval case id → run manifest (dataset hash, prompt_version,
embedding model/dim, LLM model, retrieval funnel config, index manifest).
Any answer can be traced back to exact chunks and versions.

## Audit vs observability
Observability = debugging/performance (sampled, retained short). Audit =
authz decisions, append-only, never sampled, auditor-readable, retained per
compliance policy. Different stores, different access.

## Debugging a bad answer (worked example)
1. Get `trace_id`/`thread_id` from the API response.
2. Grafana → Tempo: open trace; check `rag.safety_action`, grader verdict,
   retrieval scores, verifier groundedness.
3. CLI: `marag traces results/runs/<run>/traces.jsonl` for eval runs.
4. Inspect checkpoint state: `GET /v1/threads/{thread_id}/state`.
5. Replay: resume from checkpoint (`invoke(None)`) after fixing config;
   idempotency keys prevent duplicate tool effects.
6. Add the case to the golden set (regression) before closing.

## Dashboards to build
Request rate/latency p50/p95/p99; abstention + safety-action mix; retrieval
score distribution; token/cost per tenant; tool error rate; checkpoint
resumes; eval gate history (pass rate by slice); audit deny rate.

## SLOs / error budgets (starting points)
Availability 99.9% (prod profile), p95 answer latency <5s (hosted LLM) /
<500ms (extractive), leakage = 0 (hard), eval gate green on main.
Runbook: leakage alert → revoke principal, preserve audit, rotate keys;
latency burn → check provider failover + Qdrant saturation; abstention
spike → check index manifest/embedding drift. See DESIGN.md, METRICS.md.
