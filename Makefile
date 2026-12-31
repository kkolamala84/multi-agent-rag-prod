.PHONY: install test lint typecheck eval allure up down seed ask serve mcp-server
install:
	python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'
test:
	MARAG_EMBEDDING_PROVIDER=hashing .venv/bin/python -m pytest tests -q
lint:
	.venv/bin/ruff check src evals tests
typecheck:
	.venv/bin/mypy src/multi_agent_rag/policy.py src/multi_agent_rag/context_budget.py src/multi_agent_rag/state.py --ignore-missing-imports
eval:
	MARAG_EMBEDDING_PROVIDER=hashing .venv/bin/python -m evals.runner
allure:
	@LATEST=$$(ls -t results/runs 2>/dev/null | head -1); \
	if [ -z "$$LATEST" ]; then echo "No eval runs found - run 'make eval' first"; exit 1; fi; \
	echo "Generating Allure HTML report from run $$LATEST"; \
	if command -v allure >/dev/null 2>&1; then \
	  allure generate results/runs/$$LATEST/allure-results -o allure-report --clean; \
	else \
	  npx --yes allure@3 generate results/runs/$$LATEST/allure-results -o allure-report --clean; \
	fi; \
	echo "Report: allure-report/index.html (serve with: python3 -m http.server -d allure-report 8080)"
up:
	docker compose up --build
down:
	docker compose down
seed:
	MARAG_EMBEDDING_PROVIDER=hashing .venv/bin/marag seed
ask:
	MARAG_EMBEDDING_PROVIDER=hashing .venv/bin/marag ask "$(Q)"
serve:
	MARAG_EMBEDDING_PROVIDER=hashing .venv/bin/marag serve
mcp-server:
	MARAG_EMBEDDING_PROVIDER=hashing .venv/bin/marag mcp-server
