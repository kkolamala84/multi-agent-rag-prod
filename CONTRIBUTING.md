# Contributing

- Feature branch + PR; never commit directly to main.
- `make test && make eval && make lint` must pass. Eval gate failures block merge.
- New agents/tools need: span coverage, budget bounds, RBAC scope, eval cases.
- Golden dataset changes: bump dataset version, update DATASET_CARD.md,
  never tune prompts on held-out cases.
- Pin dependency upgrades via eval-gated PRs (LangGraph/LangChain/MCP churn).
