# Independent reviews (2026-12-30) and resolutions

Three read-only reviewers ran in parallel after the initial build passed:
architecture/production, security, evals/dataset. Verdicts were harsh and
largely correct: the skeleton was sound, but several prod claims were
implemented as silent fallbacks. Critical/major fixes applied:

## Architecture & production
- **Fixed:** Postgres checkpointer now fails fast instead of silently falling
  back to in-memory; Dockerfile installs `.[prod,embeddings]`; reducer reset
  sentinel clears retrieved/tool_results per turn and on rewrite (stale-chunk
  contamination); thread ownership enforced (tenant:user prefix) on chat and
  state; idempotency key is stable sha256 (was process-salted `hash()`);
  metadata filters intersect user+QU and `doc_types`/`doc_type` unified;
  gateway cache key includes groups; context-overflow metric is real.
- **Deferred (documented in HA.md):** data-tier K8s operators/Helm (API tier
  HA-ready, data tier operator-provided), durable idempotency table,
  per-Send partial degradation, OTLP metric exporter wiring, budget deadline
  enforcement, subprocess kill-9 recovery test. These need a live
  Postgres/Qdrant environment to verify honestly.

## Security
- **Fixed:** MCP server no longer accepts tenant_id; principal from server
  config, least-privilege viewer default (was unauthenticated admin);
  service/gateway defaults viewer/internal (was admin/restricted); no default
  API key; prod startup validation rejects missing auth/docs enabled;
  sanitize_untrusted wired into context packing; canary planted in generator
  prompt; audit reads tenant-scoped; memory LIKE wildcards escaped;
  calculator exponent bounded; compose data ports bound to localhost;
  PyJWT declared in prod extra.
- **Deferred:** JWT iss/aud pinning (needs IdP values), editor overwrite/
  ownership rules, durable audit store, distributed rate limiting, Presidio
  NER. Tracked as prod-hardening backlog in SECURITY.md/COMPLIANCE.md.

## Evals & dataset
- **Fixed:** gate enforces required scorers + PII/toxicity counts + per-slice
  minima for every slice; per-scorer pass thresholds (facts/citations/spans/
  disclaimer = 1.0); trajectory requires safety span; span completeness
  path-conditional + PII scan of attribute values; safety-content scorer
  verifies answer content per action; RBAC leakage normalized matching +
  forbidden-doc retrieval check; groundedness computed independently in
  harness; tool selection penalizes extra calls; held-out/smoke split;
  manifest corpus+gate hashes; overall Wilson interval; doc counts corrected.
- **Deferred:** judge calibration expansion (current κ=0.375 on n=10 is below
  bar — judge is optional/unwired and must not gate until ≥100 stratified
  labels), red-team family expansion to ≥5 variants each, slice growth for
  statistical power (safety 6/6 Wilson lower bound 0.61 — tripwire, not proof).

## Re-verification after fixes
30 tests passed; eval gate PASS 52/54 (0.963), leakage/PII/toxicity = 0,
held-out split PASS; ruff clean. Known weak slice: cross-document.
