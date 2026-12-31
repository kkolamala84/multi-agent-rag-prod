"""ToolGateway: every tool call — built-in LangChain tools or external MCP
tools — goes through one policy path: allowlist, schema validation, scopes,
timeout, retry (idempotent only), circuit breaker, audit, HITL approval for
sensitive tools, idempotency keys, untrusted-result sanitization."""
from __future__ import annotations

import ast
import hashlib
import json
import math
import operator
import threading
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from .redaction import hash_text, redact
from .resilience import BULKHEADS, CircuitBreaker
from .telemetry import record_metric, span

MAX_RESULT_CHARS = 8000


@dataclass
class ToolSpec:
    name: str
    description: str
    args_schema: type[BaseModel]
    fn: Any  # callable(**args) -> Any
    scopes: set[str] = field(default_factory=lambda: {"read"})
    sensitive: bool = False
    idempotent: bool = True
    source: str = "builtin"  # builtin | mcp:<server>
    definition_hash: str = ""

    def compute_hash(self) -> str:
        payload = json.dumps({"name": self.name, "description": self.description,
                              "schema": self.args_schema.model_json_schema()},
                             sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


@dataclass
class ToolResult:
    tool: str
    ok: bool
    output: Any = None
    error: str = ""
    latency_ms: float = 0.0
    idempotency_key: str = ""
    cached: bool = False


class ToolGateway:
    def __init__(self, audit_sink: list | None = None):
        self._tools: dict[str, ToolSpec] = {}
        self._breakers: dict[str, CircuitBreaker] = {}
        self._idempotency: dict[str, ToolResult] = {}
        self._lock = threading.Lock()
        self.audit: list[dict] = audit_sink if audit_sink is not None else []

    def register(self, spec: ToolSpec) -> None:
        spec.definition_hash = spec.compute_hash()
        self._tools[spec.name] = spec
        self._breakers[spec.name] = CircuitBreaker(f"tool:{spec.name}", 5, 30)

    def register_langchain_tool(self, tool: StructuredTool, scopes=None,
                                sensitive: bool = False, source: str = "builtin") -> None:
        self.register(ToolSpec(
            name=tool.name, description=tool.description,
            args_schema=tool.args_schema, fn=lambda **kw: tool.invoke(kw),
            scopes=scopes or {"read"}, sensitive=sensitive, source=source))

    def list_tools(self) -> list[dict]:
        return [{"name": t.name, "description": t.description, "source": t.source,
                 "scopes": sorted(t.scopes), "sensitive": t.sensitive,
                 "definition_hash": t.definition_hash,
                 "schema": t.args_schema.model_json_schema()}
                for t in self._tools.values()]

    def call(self, name: str, args: dict, *, tenant_id: str, user_id: str,
             scopes: set[str], approved: bool = False,
             idempotency_key: str = "", timeout_s: float = 10.0) -> ToolResult:
        started = time.perf_counter()
        key = idempotency_key or hashlib.sha256(
            json.dumps([tenant_id, name, args], sort_keys=True).encode()).hexdigest()[:24]
        with span(f"execute_tool {name}", {
                "gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": name,
                "gen_ai.tool.call.id": key,
                "rag.tool.args.hash": hash_text(json.dumps(args, sort_keys=True))}) as sp:
            result = self._call_inner(name, args, scopes, approved, key, timeout_s)
            result.latency_ms = round((time.perf_counter() - started) * 1000, 2)
            result.idempotency_key = key
            sp.set_attributes({"rag.tool.ok": result.ok, "rag.tool.cached": result.cached,
                               "rag.latency_ms": result.latency_ms})
            if not result.ok:
                record_metric("tool_errors", 1, {"tool": name})
            self.audit.append({
                "ts": time.time(), "tool": name, "tenant_hash": hash_text(tenant_id),
                "user_hash": hash_text(user_id), "ok": result.ok,
                "error": result.error, "idempotency_key": key,
                "args_hash": hash_text(json.dumps(args, sort_keys=True)),
                "latency_ms": result.latency_ms,
            })
            return result

    def _call_inner(self, name, args, scopes, approved, key, timeout_s) -> ToolResult:
        spec = self._tools.get(name)
        if spec is None:
            return ToolResult(name, False, error=f"tool not allowlisted: {name}")
        if not spec.scopes.issubset(scopes):
            return ToolResult(name, False, error=f"missing scopes {spec.scopes - scopes}")
        if spec.sensitive and not approved:
            return ToolResult(name, False, error="approval_required")
        try:
            validated = spec.args_schema.model_validate(args)  # extra=forbid schemas
        except Exception as exc:
            return ToolResult(name, False, error=f"invalid arguments: {exc}")
        if spec.idempotent:
            with self._lock:
                if key in self._idempotency:
                    cached = self._idempotency[key]
                    return ToolResult(name, cached.ok, cached.output, cached.error,
                                      idempotency_key=key, cached=True)
        outcome: dict = {}

        def run():
            try:
                outcome["value"] = self._breakers[name].call(
                    lambda: spec.fn(**validated.model_dump()))
            except Exception as exc:
                outcome["error"] = f"{type(exc).__name__}: {exc}"

        with BULKHEADS["tools"]:
            thread = threading.Thread(target=run, daemon=True)
            thread.start()
            thread.join(timeout_s)
        if thread.is_alive():
            return ToolResult(name, False, error=f"tool timeout after {timeout_s}s")
        if "error" in outcome:
            return ToolResult(name, False, error=outcome["error"])
        output = outcome.get("value")
        # Tool results are untrusted data: redact, cap size, never instructions.
        if isinstance(output, str):
            output = redact(output)[:MAX_RESULT_CHARS]
        result = ToolResult(name, True, output=output)
        if spec.idempotent:
            with self._lock:
                self._idempotency[key] = result
        return result


# --- Built-in LangChain tools -------------------------------------------------

class SearchArgs(BaseModel):
    model_config = {"extra": "forbid"}
    query: str = Field(min_length=1, max_length=500)
    top_k: int = Field(default=5, ge=1, le=20)


class FetchChunkArgs(BaseModel):
    model_config = {"extra": "forbid"}
    chunk_id: str = Field(min_length=1, max_length=128)


class CalculatorArgs(BaseModel):
    model_config = {"extra": "forbid"}
    expression: str = Field(min_length=1, max_length=200)


class TimeArgs(BaseModel):
    model_config = {"extra": "forbid"}


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: lambda a, b: (_ for _ in ()).throw(ValueError("exponent too large")) if abs(b) > 64 or abs(a) > 1e6 else a ** b, ast.Mod: operator.mod,  # noqa: E501
        ast.USub: operator.neg}


def safe_calculate(expression: str) -> float:
    """AST-whitelisted arithmetic — no eval(), no names, no calls except sqrt/abs."""
    tree = ast.parse(expression, mode="eval")

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in {"sqrt", "abs"} and len(node.args) == 1:
            return math.sqrt(ev(node.args[0])) if node.func.id == "sqrt" else abs(ev(node.args[0]))
        raise ValueError("disallowed expression")

    return ev(tree)


def build_builtin_tools(store, tenant_id: str, acl_groups: list[str], principal=None) -> list[StructuredTool]:
    """LangChain StructuredTools bound to the caller's tenant/ACL context.
    Tenant is captured from authenticated identity, never from tool args."""

    def search_documents(query: str, top_k: int = 5) -> str:
        chunks = store.search(query, tenant_id, acl_groups, top_k=top_k, principal=principal)
        return json.dumps([{"citation": c.citation(), "doc_id": c.doc_id,
                            "chunk_id": c.chunk_id, "score": round(c.score, 4),
                            "text": c.text[:500]} for c in chunks])

    def fetch_chunk(chunk_id: str) -> str:
        chunks = store.search(chunk_id, tenant_id, acl_groups, top_k=20, principal=principal)
        for c in chunks:
            if c.chunk_id == chunk_id:
                return json.dumps({"citation": c.citation(), "text": c.text})
        return json.dumps({"error": "chunk not found or not accessible"})

    def calculator(expression: str) -> str:
        return str(safe_calculate(expression))

    def current_time() -> str:
        return datetime.now(UTC).isoformat()

    return [
        StructuredTool.from_function(search_documents, name="search_documents",
            description="Search the knowledge base (hybrid dense+BM25). Use for factual lookup.",
            args_schema=SearchArgs),
        StructuredTool.from_function(fetch_chunk, name="fetch_chunk",
            description="Fetch one chunk by ID if accessible to the caller.",
            args_schema=FetchChunkArgs),
        StructuredTool.from_function(calculator, name="calculator",
            description="Evaluate a simple arithmetic expression, e.g. '12.5 * 4 + sqrt(81)'.",
            args_schema=CalculatorArgs),
        StructuredTool.from_function(current_time, name="current_time",
            description="Current UTC time in ISO format.", args_schema=TimeArgs),
    ]
