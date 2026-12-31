"""12-factor configuration. Secrets come from env/secret manager, never code."""
from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MARAG_", env_file=".env", extra="ignore")

    env: str = "dev"
    service_name: str = "multi-agent-rag"
    api_keys: str = ""  # comma-separated; rotate via secret manager
    api_keys_json: str = ""  # JSON map key -> {user_id, tenant_id, roles, groups, clearance}
    jwt_secret: str = ""     # HS256 (dev/internal); prod prefers JWKS
    jwt_jwks_url: str = ""   # RS256 JWKS endpoint for prod IdP
    docs_enabled: bool = True
    cors_origins: str = ""  # explicit allowlist, comma-separated; empty = no CORS
    max_body_bytes: int = 1_000_000
    rate_limit_per_minute: int = 120

    # Vector store
    qdrant_mode: str = "memory"  # memory | server
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    collection: str = "knowledge_base"
    embedding_dim: int = 384
    embedding_provider: str = "sentence-transformers"  # sentence-transformers | hashing | openai
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    # LLM
    llm_provider: str = "extractive"  # extractive | openai-compatible
    llm_model: str = "extractive-v1"
    llm_base_url: str = "http://localhost:8001/v1"  # self-hosted OpenAI-compatible default
    llm_api_key: str = ""
    llm_fallback_model: str = ""  # secondary provider model before extractive fallback
    temperature: float = 0.0

    # Durability / memory
    checkpointer: str = "sqlite"  # memory | sqlite | postgres
    checkpoint_db: str = "./checkpoints.db"
    postgres_dsn: str = ""
    memory_store: str = "memory"  # memory | sqlite | postgres

    # Budgets / loop bounds (every loop bounded — see docs/ARCHITECTURE.md)
    max_sub_queries: int = 5
    max_rewrite_attempts: int = 2
    max_verify_attempts: int = 1
    max_tool_calls: int = 8
    recursion_limit: int = 50
    run_timeout_seconds: float = 60.0
    token_budget: int = 20_000
    cost_budget_usd: float = 1.0
    # Retrieval top-k counts CHUNKS, not documents (see docs/ARCHITECTURE.md)
    retrieval_prefetch_k: int = 50       # dense top-50 + sparse top-50 per sub-query
    retrieval_candidate_k: int = 40      # RRF-fused candidate pool
    retrieval_top_k_per_query: int = 5   # chunks kept per sub-query after rerank
    retrieval_max_context_chunks: int = 10  # cap to generator across sub-queries
    retrieval_max_chunks_per_doc: int = 4   # diversity cap per document
    top_k: int = 5
    candidate_k: int = 50
    min_retrieval_score: float = 0.012  # RRF score scale; calibrated on golden set
    require_tool_approval: bool = False

    # Observability
    otel_exporter: str = "none"  # none | console | otlp
    otel_endpoint: str = "http://localhost:4318/v1/traces"
    capture_content: bool = False  # opt-in; default hashes + lengths only
    log_level: str = "INFO"

    # MCP client allowlist: JSON list of {name, transport, command/args or url}
    mcp_servers_json: str = "[]"

    def api_key_set(self) -> set[str]:
        return {k.strip() for k in self.api_keys.split(",") if k.strip()}


def load_settings(**overrides) -> Settings:
    settings = Settings(**overrides)
    if settings.env == "prod":
        if not (settings.api_keys or settings.api_keys_json
                or settings.jwt_secret or settings.jwt_jwks_url):
            raise RuntimeError("prod requires real auth config (no default keys)")
        if settings.docs_enabled:
            raise RuntimeError("prod requires MARAG_DOCS_ENABLED=false")
    return settings
