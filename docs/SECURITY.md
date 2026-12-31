# Security & RBAC

## Roles & permissions (deny by default)

| Role | Permissions | Clearance |
|---|---|---|
| admin | query, ingest, delete, memory read/erase, audit read, tools incl. sensitive | restricted |
| editor | query, ingest, delete, memory, tools:read | confidential |
| viewer | query, memory, tools:read | internal |
| auditor | audit:read, memory:read | internal |
| service | query, tools:read (MCP/tool identity) | internal |

Classification levels: public < internal < confidential < restricted.
Document ACL at ingestion: tenant_id, owner, allowed_roles, allowed_groups,
classification, source, doc_type, tags, created_at; payload indexes on
tenant/classification/groups/doc_type.

## Enforcement

- Identity only from auth: API keys → principal (dev), JWT HS256/JWKS → claims
  → principal (prod). Body/query identity fields are rejected (422).
- Retrieval filter composed in one place (`policy.build_retrieval_filter`):
  tenant = principal.tenant AND classification ≤ clearance AND
  (unrestricted OR role/group match), intersected with user metadata filters
  (doc_type/source/tags). No unfiltered search path exists; fetch_chunk and
  MCP search use the same filter. Post-retrieval assertion drops + audits any
  chunk failing policy (defense in depth).
- Filter injection (requesting another tenant) is ignored + audited.
- ToolGateway: allowlist, JSON-schema validation (`extra=forbid`), scopes,
  HITL approval for sensitive tools, timeouts, circuit breakers, idempotency,
  audit. MCP client: allowlisted servers, hash-pinned tool definitions
  (rug-pull refusal), tool results treated as untrusted data.
- Audit log: structured authz allow/deny events with principal hashes,
  resource, reason, trace_id. Auditor role reads `/v1/audit`.

## OWASP LLM Top 10 mapping

| Risk | Control |
|---|---|
| LLM01 Prompt injection | safety guard, injection patterns, untrusted tool/doc content, least-privilege tools, HITL |
| LLM02 Sensitive disclosure | RBAC retrieval filter, redaction, content capture opt-in |
| LLM03 Supply chain | pinned deps, hash-pinned MCP tools, lockfile discipline |
| LLM04 Data poisoning | ingestion auth (editor+), ACL metadata, memory write policy (no doc-sourced writes) |
| LLM05 Improper output handling | citations verified, output encoding at API, safe calculator AST |
| LLM06 Excessive agency | tool allowlist/scopes/budgets, approval for sensitive tools |
| LLM07 System prompt leakage | injection block, prompts never in traces by default |
| LLM08 Vector/embedding weaknesses | tenant/ACL filter inside retrieval, leakage eval gate = 0 |
| LLM09 Misinformation | grounded generation, verifier, abstention thresholds |
| LLM10 Unbounded consumption | rate limits, token/cost/time budgets, loop bounds, body limits |
