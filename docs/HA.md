# High availability / no single point of failure

## Prod profile (Kubernetes, multi-AZ)

- API/MCP: ≥3 stateless replicas across AZs, HPA, PodDisruptionBudget
  (minAvailable 2), topology spread, startup/readiness/liveness probes
  (liveness never checks dependencies), rolling update maxUnavailable=0.
- Qdrant: 3+ peers, replication_factor=2 (3 for critical), payload indexes,
  snapshots to object storage + restore drills, collection alias swap for
  zero-downtime reindex. Qdrant is rebuildable from source documents.
- Postgres (checkpoints + memory store): managed HA / CloudNativePG,
  primary + standbys multi-AZ, PgBouncer, WAL PITR backups, tested restores.
- Redis: Sentinel/Cluster or managed; cache loss = degradation, not outage;
  durable queue with DLQ + idempotent consumers for ingestion jobs.
- LLM/embeddings: failover chain primary → secondary → extractive fallback →
  abstain. Reranker down → RRF order. Circuit breakers per dependency,
  bulkheads (retrieval/LLM/tool semaphores), retries with backoff+jitter only
  for idempotent ops, timeouts everywhere, load shedding (429 + Retry-After).
- Checkpoint resume: any replica can resume any thread from Postgres
  checkpoints; tool side effects idempotency-keyed from durable state.
- OTel Collector ≥2 replicas; SDK batch/drop so telemetry never blocks.

## Dev profile SPOFs (stated plainly)

docker-compose = single host, single Qdrant/Postgres/Redis containers, local
volumes, provider APIs. Acceptable for dev/demo only; HA is claimed only for
the prod profile. `--profile ha` adds a second API replica to smoke-test.

## Remaining SPOFs even in prod

Single region (multi-region active-active usually unjustified), single IdP,
single LLM provider if failover isn't truly independent, DNS/LB (managed HA),
deploy pipeline/human error. State these in your threat model.

## RTO/RPO targets (example)

AZ failure: RTO minutes (replicas + clustered data), RPO 0 for Postgres with
synchronous standby (latency cost), Qdrant RPO = snapshot interval (rebuildable).
Region failure: RTO hours, RPO = backup interval. Chaos tests: kill pod,
Qdrant peer loss, Postgres failover, provider 429/500 injection, MCP hang —
see tests/test_checkpoint_recovery.py for the resume contract.
