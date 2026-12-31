"""Long-term cross-thread memory (LangGraph Store) + write policy.

Namespaces are derived from authenticated identity: (tenant, user, type).
Only verified facts/preferences are written — never secrets, PII, or raw
transcripts; retrieved-document content can never write memory (poisoning).
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time

from langgraph.store.base import BaseStore, Item, SearchItem
from langgraph.store.memory import InMemoryStore

from .redaction import redact
from .telemetry import span

_SECRET_HINT = re.compile(r"(?i)(password|api[_-]?key|secret|token|ssn|credit card)")


class SqliteStore(BaseStore):
    """Durable local long-term store implementing the LangGraph BaseStore
    interface subset used here (get/put/search/delete). Prod: Postgres store
    from langgraph-checkpoint-postgres behind the same interface."""

    def __init__(self, path: str = "./memory.db"):
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock, self._conn:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS memory (ns TEXT, key TEXT, value TEXT, "
                "created_at REAL, updated_at REAL, PRIMARY KEY (ns, key))")

    def put(self, namespace, key, value, index=None, *, ttl=None) -> None:
        now = time.time()
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO memory VALUES (?,?,?,?,?) ON CONFLICT(ns,key) "
                "DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                (json.dumps(list(namespace)), key, json.dumps(value), now, now))

    def get(self, namespace, key, *, refresh_ttl=None):
        with self._lock:
            row = self._conn.execute(
                "SELECT value, created_at, updated_at FROM memory WHERE ns=? AND key=?",
                (json.dumps(list(namespace)), key)).fetchone()
        if not row:
            return None
        return Item(value=json.loads(row[0]), key=key, namespace=tuple(namespace),
                    created_at=row[1], updated_at=row[2])

    def delete(self, namespace, key) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM memory WHERE ns=? AND key=?",
                               (json.dumps(list(namespace)), key))

    def search(self, namespace_prefix, /, *, query=None, filter=None, limit=10,
               offset=0, refresh_ttl=None):
        prefix = json.dumps(list(namespace_prefix))[:-1].replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        with self._lock:
            rows = self._conn.execute(
                "SELECT ns,key,value,created_at,updated_at FROM memory WHERE ns LIKE ? ESCAPE '\\'",
                (prefix + "%",)).fetchall()
        items = []
        for ns, key, value, created, updated in rows:
            val = json.loads(value)
            if query and query.lower() not in json.dumps(val).lower():
                continue
            items.append(SearchItem(value=val, key=key, namespace=tuple(json.loads(ns)),
                                    created_at=created, updated_at=updated))
        return items[offset:offset + limit]

    def batch(self, ops):  # pragma: no cover - interface completeness
        raise NotImplementedError("use get/put/search/delete")

    async def abatch(self, ops):  # pragma: no cover
        raise NotImplementedError("use get/put/search/delete")


def build_store(settings) -> BaseStore:
    if settings.memory_store == "sqlite":
        return SqliteStore("./memory.db")
    if settings.memory_store == "postgres" and settings.postgres_dsn:
        try:
            from langgraph.store.postgres import PostgresStore
            store = PostgresStore.from_conn_string(settings.postgres_dsn)
            store.setup()
            return store
        except Exception:
            pass  # fall back rather than fail startup; readiness reports it
    return InMemoryStore()


def ns(tenant_id: str, user_id: str, kind: str) -> tuple:
    return (tenant_id, user_id, kind)


def read_memory(store, tenant_id: str, user_id: str, limit: int = 10) -> list[dict]:
    with span("memory.read", {"rag.memory.namespace": "tenant/user"}):
        items = []
        for kind in ("semantic", "episodic"):
            for item in store.search(ns(tenant_id, user_id, kind), limit=limit):
                items.append({"kind": kind, "key": item.key, "value": item.value})
        return items


def write_memory(store, tenant_id: str, user_id: str, facts: list[dict]) -> int:
    """Write policy: verified facts/preferences only; secrets/PII rejected;
    dedupe by content hash; provenance recorded."""
    written = 0
    with span("memory.write", {"rag.memory.candidates": len(facts)}):
        for fact in facts:
            text = str(fact.get("text", "")).strip()
            if not text or _SECRET_HINT.search(text) or fact.get("verified") is not True:
                continue
            if redact(text) != text:
                continue  # contains PII/secret pattern
            key = hashlib.sha256(text.lower().encode()).hexdigest()[:16]
            kind = fact.get("kind", "semantic")
            store.put(ns(tenant_id, user_id, kind), key,
                      {"text": text, "source": fact.get("source", "conversation"),
                       "confidence": fact.get("confidence", 0.8), "ts": time.time()})
            written += 1
    return written


def erase_memory(store, tenant_id: str, user_id: str) -> int:
    """Privacy erasure: delete all long-term memory for the user."""
    deleted = 0
    for kind in ("semantic", "episodic", "procedural"):
        for item in store.search(ns(tenant_id, user_id, kind), limit=1000):
            store.delete(ns(tenant_id, user_id, kind), item.key)
            deleted += 1
    return deleted
