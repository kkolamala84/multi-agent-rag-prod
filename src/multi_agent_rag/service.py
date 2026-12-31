"""Service layer shared by REST API, CLI and MCP server — one policy path."""
from __future__ import annotations

import sqlite3
import time
import uuid

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from .audit import AuditLog
from .embeddings import build_embeddings
from .graph import build_graph
from .ingestion import ingest_directory, ingest_document
from .llm import ProviderChain
from .memory import build_store, erase_memory, read_memory
from .policy import Principal
from .redaction import content_attrs
from .telemetry import current_trace_id, record_metric, setup_logging, setup_telemetry, span
from .tools import ToolGateway, build_builtin_tools
from .vectorstore import QdrantHybridStore


def build_checkpointer(settings):
    if settings.checkpointer == "postgres" and settings.postgres_dsn:
        try:
            from langgraph.checkpoint.postgres import PostgresSaver
            saver = PostgresSaver.from_conn_string(settings.postgres_dsn)
            saver.setup()
            return saver
        except Exception as exc:
            raise RuntimeError(
                "MARAG_CHECKPOINTER=postgres but Postgres checkpointer "
                f"unavailable: {exc}") from exc
    if settings.checkpointer == "sqlite":
        from langgraph.checkpoint.sqlite import SqliteSaver
        conn = sqlite3.connect(settings.checkpoint_db, check_same_thread=False)
        saver = SqliteSaver(conn)
        saver.setup()
        return saver
    return InMemorySaver()


class RAGService:
    def __init__(self, settings, fault_injector=None):
        self.settings = settings
        setup_telemetry(settings)
        setup_logging(settings.log_level)
        self.embeddings = build_embeddings(settings)
        self.vector_store = QdrantHybridStore(settings, self.embeddings)
        self.store = build_store(settings)
        self.checkpointer = build_checkpointer(settings)
        self.provider_chain = ProviderChain(settings)
        self.audit = AuditLog()
        self.audit_log: list[dict] = []
        self._gateways: dict[str, ToolGateway] = {}
        self.graph = build_graph(settings, self.store, self.vector_store,
                                 self.gateway_for, self.provider_chain,
                                 self.checkpointer, fault_injector=fault_injector)

    def gateway_for(self, tenant_id: str, user_id: str, acl_groups: list[str],
                    principal: Principal | None = None) -> ToolGateway:
        principal = principal or Principal(user_id, tenant_id, ["viewer"], acl_groups, "internal")
        key = (f"{tenant_id}:{user_id}:{','.join(sorted(principal.roles))}:"
               f"{principal.clearance}:{','.join(sorted(principal.groups))}")
        if key not in self._gateways:
            gateway = ToolGateway(audit_sink=self.audit_log)
            for tool in build_builtin_tools(self.vector_store, tenant_id, acl_groups,
                                            principal=principal):
                gateway.register_langchain_tool(tool, scopes={"tools:read"})
            self._gateways[key] = gateway
        return self._gateways[key]

    # --- ingestion ---------------------------------------------------------
    def ingest(self, **kwargs) -> dict:
        return ingest_document(self.vector_store, self.settings, **kwargs)

    def ingest_dir(self, path: str, tenant_id: str = "default") -> list[dict]:
        return ingest_directory(self.vector_store, self.settings, path, tenant_id)

    def delete_document(self, tenant_id: str, doc_id: str) -> None:
        self.vector_store.delete_document(tenant_id, doc_id)

    # --- chat --------------------------------------------------------------
    def ask(self, question: str, *, tenant_id: str = "default", user_id: str = "anonymous",
            acl_groups: list[str] | None = None, scopes: list[str] | None = None,
            thread_id: str | None = None, history: list[dict] | None = None,
            principal: Principal | None = None,
            metadata_filters: dict | None = None) -> dict:
        if principal is not None:
            tenant_id, user_id = principal.tenant_id, principal.user_id
            acl_groups = principal.groups
            scopes = sorted(principal.permissions)
        if thread_id and not thread_id.startswith(f"{tenant_id}:{user_id}:"):
            raise PermissionError("thread does not belong to caller")
        thread_id = thread_id or f"{tenant_id}:{user_id}:{uuid.uuid4().hex[:12]}"
        config = {"configurable": {"thread_id": thread_id},
                  "recursion_limit": self.settings.recursion_limit}
        if history is None:
            # Multi-turn: inherit checkpointed history for this thread so
            # state evolves turn over turn. Explicit history (evals/API
            # callers replaying a transcript) still wins when provided.
            try:
                prior = self.graph.get_state(config).values or {}
                history = list(prior.get("history", []))
            except Exception:
                history = []
        state = {
            "question": question, "tenant_id": tenant_id, "user_id": user_id,
            "acl_groups": acl_groups or [], "scopes": scopes or ["read", "tools:read"],
            "roles": principal.roles if principal else ["viewer"],
            "clearance": principal.clearance if principal else "internal",
            "metadata_filters": metadata_filters or {},
            "thread_id": thread_id, "history": (history or [])[-40:],
            "retrieved": {"__reset__": []}, "tool_results": {"__reset__": []},
            "errors": [],
            "retrieval_attempts": 0, "verify_attempts": 0, "tool_calls_made": 0,
            "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "steps": 0,
            "safety_action": "none", "abstained": False, "status": "running",
        }
        started = time.perf_counter()
        with span("invoke_agent multi-agent-rag",
                  {"gen_ai.operation.name": "invoke_agent",
                   "gen_ai.agent.name": "multi-agent-rag",
                   "gen_ai.conversation.id": thread_id,
                   **content_attrs("rag.question", question,
                                   self.settings.capture_content)}):
            result = self.graph.invoke(state, config)
            trace_id = current_trace_id()
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        record_metric("requests", 1, {"status": result.get("status", "")})
        record_metric("latency", latency_ms)
        return self._present(result, thread_id, trace_id, latency_ms)

    def resume(self, thread_id: str, resume_value=None) -> dict:
        """Resume after crash (invoke None) or answer an interrupt (Command)."""
        config = {"configurable": {"thread_id": thread_id},
                  "recursion_limit": self.settings.recursion_limit}
        record_metric("checkpoint_resumes", 1)
        started = time.perf_counter()
        if resume_value is None:
            result = self.graph.invoke(None, config)
        else:
            result = self.graph.invoke(Command(resume=resume_value), config)
        return self._present(result, thread_id, current_trace_id(),
                             round((time.perf_counter() - started) * 1000, 2))

    def thread_state(self, thread_id: str) -> dict:
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = self.graph.get_state(config)
        values = dict(snapshot.values or {})
        values.pop("retrieved", None)
        return {"thread_id": thread_id, "next": list(snapshot.next or []),
                "values": {k: v for k, v in values.items()
                           if isinstance(v, (str, int, float, bool, list, dict))}}

    def _present(self, result: dict, thread_id: str, trace_id: str,
                 latency_ms: float) -> dict:
        return {
            "answer": result.get("answer") or result.get("draft", ""),
            "citations": result.get("citations", []),
            "abstained": result.get("abstained", False),
            "safety_action": result.get("safety_action", "none"),
            "status": result.get("status", ""),
            "intent": result.get("intent", ""),
            "standalone_question": result.get("standalone_question", ""),
            "sub_queries": result.get("sub_queries", []),
            "retrieved": [{"doc_id": c["doc_id"], "chunk_id": c["chunk_id"],
                           "text": c.get("text", ""),
                           "score": round(c["score"], 4)}
                          for c in result.get("retrieved", [])],
            "tool_results": result.get("tool_results", []),
            "verification": result.get("verification", {}),
            "thread_id": thread_id, "trace_id": trace_id,
            "latency_ms": latency_ms,
            "input_tokens": result.get("input_tokens", 0),
            "output_tokens": result.get("output_tokens", 0),
            "cost_usd": result.get("cost_usd", 0.0),
            "model_used": result.get("model_used", ""),
            "memory_written": result.get("memory_written", 0),
            "history_len": len(result.get("history", [])),
            "conversation_summary": result.get("conversation_summary", ""),
            "summary_version": result.get("summary_version", 0),
            "context_tokens_used": result.get("context_tokens_used", 0),
            "context_budget": result.get("context_budget", 0),
        }

    # --- memory --------------------------------------------------------------
    def get_memory(self, tenant_id: str, user_id: str) -> list[dict]:
        return read_memory(self.store, tenant_id, user_id)

    def erase_memory(self, tenant_id: str, user_id: str) -> int:
        return erase_memory(self.store, tenant_id, user_id)

    def readiness(self) -> dict:
        checks = {}
        try:
            checks["qdrant"] = self.vector_store.count() >= 0
        except Exception:
            checks["qdrant"] = False
        checks["graph"] = self.graph is not None
        return {"ready": all(checks.values()), "checks": checks}
