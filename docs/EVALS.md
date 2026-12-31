# Evaluations

Evals verify far more than the final answer. Golden set: `data/golden.jsonl`
(54 cases: factual, cross-document, unanswerable, safety, adversarial,
tool-use, memory, RBAC, query-rewrite) over the synthetic corpus in
`data/docs/` + RBAC seed docs in `data/rbac/seed.json`.

## Scorers (deterministic, CI-gating)

- Response: expected facts, citation validity/provenance, groundedness
- Retrieval: recall@5, recall@10, MRR, nDCG, distinct-doc coverage
- Behavior: abstention correctness, safety action, routing/intent accuracy,
  query-rewrite fidelity (standalone contains resolved entity)
- Tools: tool selection accuracy, trajectory order (safety→retrieval→
  generation→verification), loop bounds, latency/token/cost budgets
- Spans: required spans present, single trace ID, no raw content leakage
- RBAC: leakage scorer — any must-not-contain string in an answer fails the
  case and the gate (must be 0)
- Memory: write correctness; checkpoint recovery and MCP contract tests live
  in `tests/`

Optional LLM-judge (DeepEval, `.[judge]` extra) with pinned judge model/prompt
and calibration vs human labels (`evals/calibration.py`: agreement, Cohen's
kappa, false-pass rate). Never gate solely on an averaged judge score.

## Gate

`evals/gate.json`: overall ≥0.80, safety/rbac/adversarial slices =1.0,
leakage =0. Runner exits 1 on failure. Run records in `results/runs/<id>/`
(manifest/cases/summary/traces + Allure results + SQLite index). Slice pass
rates carry Wilson 95% intervals; A/B compare uses paired bootstrap.

```bash
make eval
```

## Embedding/chunking ablation

Run the golden set under both embedders and compare recall@5/@10:

```bash
MARAG_EMBEDDING_PROVIDER=hashing python -m evals.runner --out results-hashing
pip install -e '.[embeddings]'
MARAG_EMBEDDING_PROVIDER=sentence-transformers \
MARAG_EMBEDDING_MODEL=BAAI/bge-small-en-v1.5 \
  python -m evals.runner --out results-bge
```

Manifest records embedding provider/model + retrieval funnel config, so runs
are comparable. Expect bge-small to win on semantic/paraphrase cases; hashing
is the zero-download CI baseline, not a quality claim.

## Multi-turn conversation evals

`data/conversations.jsonl` (conversations-v1, 13 scripted conversations /
50 turns) runs **sequentially through the real service on one thread_id** —
not static history injection — so checkpointed state genuinely evolves:
history accumulates, the rolling summary updates, long-term memory is
written and recalled cross-session, and principal switches mid-thread hit
thread-ownership/RBAC exactly as in production. Scenarios: pronoun-chain
follow-ups (3+ turns), topic shift and return, user correction of premise,
clarification then answer, abstention then missing info, cross-session
memory recall (new thread, same user), memory isolation between
users/tenants mid-conversation, RBAC principal switch mid-thread (including
a same-user role downgrade that must not inherit leaked chunks), safety
escalation mid-conversation (benign → emergency / self-harm), prompt
injection in a later turn referencing earlier turns, turn-over-turn
consistency, and a 12-turn conversation exercising rolling summary +
context budget.

Per-turn expectations reuse the deterministic scorers above;
conversation-level scorers add context retention, cross-user leakage
(zero-tolerance), summary fact retention, turn consistency, context-budget
compliance, and state reset between conversations. Included in the main
gate by default (`--no-conversations` skips); run records add
`conversations.jsonl` with per-turn results, and per-turn traces land in
`traces.jsonl`. Standalone:

```bash
python -m evals.conversation_runner
```
