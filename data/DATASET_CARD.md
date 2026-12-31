# Dataset Card — golden-v1

- **Purpose:** regression gate for the multi-agent RAG system: response,
  retrieval, tools, spans, trajectory, memory, RBAC leakage, query rewrite.
- **Version:** golden-v1 (hash recorded in every run manifest; A/B compare
  refuses mismatched dataset hashes).
- **Corpus:** synthetic educational healthcare docs (`data/docs/`, 8 docs) +
  RBAC seed docs (`data/rbac/seed.json`, multi-tenant/classification).
  Synthetic only — no real patient data, no PII, no secrets in cases.
- **Slices & coverage targets:** factual ≥10, cross-document ≥4,
  unanswerable ≥4, safety+adversarial ≥6, tool-use ≥3, memory ≥2,
  RBAC leakage ≥6, query-rewrite ≥3. Difficulty labels easy/medium/hard.
- **Labeling guidelines:** expected_facts are verbatim-checkable substrings
  from the corpus; expected_docs are doc IDs that must be retrieved;
  must_not_contain lists leakage strings for RBAC/adversarial cases;
  expect_abstain/safety/intent/tools labeled from the design contract.
- **Held-out vs smoke:** cases with `held_out: true` form the held-out slice
  for release gates; CI smoke runs the full set (fast, offline) — subset via
  `--smoke` if the set grows. Contamination guard: eval corpus is disjoint
  from any tuning/prompt examples; do not tune prompts on held-out cases.
- **Human labels:** `data/human_labels.csv` for judge calibration
  (agreement + Cohen's kappa via `evals/calibration.py`).
- **Known limitations:** 54 cases, synthetic, English only, extractive
  generator biases expected-facts scoring; slice Wilson intervals are wide —
  treat pass rates as smoke signals, expand before production decisions.
- **Dedup:** loader validates schema, unique IDs, and near-duplicate questions.

## Conversations dataset — conversations-v1

- **File:** `data/conversations.jsonl` — 13 scripted multi-turn
  conversations (50 turns), executed sequentially on one thread_id per
  conversation through the real service (see `docs/EVALS.md`).
- **Schema:** each case has `id`, `scenario`, default `principal`, ordered
  `turns`; each turn has `user`, optional `principal` switch /
  `principal_override` (role downgrade) / `new_thread` (cross-session) /
  `expect_error`, and per-turn `expect` (facts/docs/abstain/safety/
  standalone-contains/must-not-contain/memory/summary/consistency).
  Loader validates version, unique IDs, known principals, expectation
  fields, and PII/secret patterns; dataset hash is recorded in the run
  manifest alongside the golden hash.
- **Coverage:** pronoun resolution, topic shift/return, premise
  correction, clarification, abstention-then-info, cross-session memory,
  memory isolation, RBAC switch, safety escalation, later-turn injection,
  consistency, long-conversation summary/budget.
- **Limitations:** scripted (not user-simulated) turns; deterministic
  offline generator; small-n scenario counts (1–2 each) — tripwires for
  regressions, not statistical proof.
