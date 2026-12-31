"""Structured append-only-style audit events for authz decisions + tool calls,
correlated with trace_id. Auditor role reads via API."""
from __future__ import annotations

import threading
import time

from .redaction import hash_text
from .telemetry import current_trace_id


class AuditLog:
    def __init__(self, max_events: int = 10_000):
        self.events: list[dict] = []
        self.max_events = max_events
        self._lock = threading.Lock()

    def record(self, event: str, principal=None, resource: str = "",
               decision: str = "", reason: str = "", **extra) -> dict:
        entry = {
            "ts": time.time(), "event": event, "decision": decision,
            "reason": reason, "resource": resource,
            "tenant_hash": hash_text(principal.tenant_id) if principal else None,
            "user_hash": hash_text(principal.user_id) if principal else None,
            "roles": list(principal.roles) if principal else [],
            "trace_id": current_trace_id(),
            **extra,
        }
        with self._lock:
            self.events.append(entry)
            if len(self.events) > self.max_events:
                self.events = self.events[-self.max_events:]
        return entry

    def list(self, limit: int = 100, tenant_id: str | None = None) -> list[dict]:
        events = self.events
        if tenant_id is not None:
            th = hash_text(tenant_id)
            events = [e for e in events if e.get("tenant_hash") in (th, None)]
        return list(reversed(events[-limit:]))
