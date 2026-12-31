"""RBAC policy: roles, permissions, clearance, and the ONE place retrieval
filters are composed. Deny by default; principal comes only from auth."""
from __future__ import annotations

from dataclasses import dataclass, field

CLASSIFICATIONS = {"public": 0, "internal": 1, "confidential": 2, "restricted": 3}

ROLE_PERMISSIONS: dict[str, set[str]] = {
    "admin": {"query", "ingest", "delete", "memory:read", "memory:erase",
              "audit:read", "tools:read", "tools:sensitive", "admin"},
    "editor": {"query", "ingest", "delete", "memory:read", "memory:erase", "tools:read"},
    "viewer": {"query", "memory:read", "memory:erase", "tools:read"},
    "auditor": {"audit:read", "memory:read"},
    "service": {"query", "tools:read"},
}
ROLE_CLEARANCE = {"admin": "restricted", "editor": "confidential",
                  "viewer": "internal", "auditor": "internal", "service": "internal"}


@dataclass
class Principal:
    user_id: str
    tenant_id: str
    roles: list[str] = field(default_factory=lambda: ["viewer"])
    groups: list[str] = field(default_factory=list)
    clearance: str = "internal"

    @property
    def permissions(self) -> set[str]:
        perms: set[str] = set()
        for role in self.roles:
            perms |= ROLE_PERMISSIONS.get(role, set())
        return perms

    def can(self, permission: str) -> bool:
        return permission in self.permissions

    @property
    def clearance_level(self) -> int:
        return CLASSIFICATIONS.get(self.clearance, 1)

    def allowed_classifications(self) -> list[str]:
        return [name for name, lvl in CLASSIFICATIONS.items()
                if lvl <= self.clearance_level]

    def to_dict(self) -> dict:
        return {"user_id": self.user_id, "tenant_id": self.tenant_id,
                "roles": self.roles, "groups": self.groups,
                "clearance": self.clearance}


def chunk_visible(principal: Principal, payload: dict) -> tuple[bool, str]:
    """Defense-in-depth post-retrieval assertion (filter should already enforce)."""
    if payload.get("tenant_id") != principal.tenant_id:
        return False, "tenant_mismatch"
    if CLASSIFICATIONS.get(payload.get("classification", "public"), 0) > principal.clearance_level:
        return False, "classification_above_clearance"
    allowed_roles = payload.get("allowed_roles") or []
    allowed_groups = payload.get("allowed_groups") or []
    if allowed_roles or allowed_groups:
        if not (set(allowed_roles) & set(principal.roles)
                or set(allowed_groups) & set(principal.groups)
                or "admin" in principal.roles):
            return False, "role_group_mismatch"
    return True, "allow"


def build_retrieval_filter(principal: Principal, metadata_filters: dict | None = None):
    """Compose Qdrant filter: tenant AND classification AND role/group,
    intersected with user metadata filters (never replaced by them).
    Filter-injection (e.g. another tenant_id) is rejected by caller audit;
    here tenant always comes from the principal."""
    from qdrant_client import models

    must: list = [
        models.FieldCondition(key="tenant_id",
                              match=models.MatchValue(value=principal.tenant_id)),
        models.FieldCondition(key="classification",
                              match=models.MatchAny(any=principal.allowed_classifications())),
    ]
    metadata_filters = metadata_filters or {}
    if metadata_filters.get("doc_types") and not metadata_filters.get("doc_type"):
        metadata_filters = {**metadata_filters, "doc_type": metadata_filters["doc_types"]}
    if metadata_filters.get("doc_type"):
        must.append(models.FieldCondition(
            key="doc_type", match=models.MatchAny(any=list(metadata_filters["doc_type"]))))
    if metadata_filters.get("source"):
        must.append(models.FieldCondition(
            key="source", match=models.MatchAny(any=list(metadata_filters["source"]))))
    if metadata_filters.get("tags"):
        must.append(models.FieldCondition(
            key="tags", match=models.MatchAny(any=list(metadata_filters["tags"]))))
    # Role/group visibility: unrestricted OR role match OR group match.
    should: list = [
        models.Filter(must=[
            models.IsEmptyCondition(is_empty=models.PayloadField(key="allowed_roles")),
            models.IsEmptyCondition(is_empty=models.PayloadField(key="allowed_groups")),
        ]),
        models.FieldCondition(key="allowed_roles",
                              match=models.MatchAny(any=principal.roles)),
    ]
    if principal.groups:
        should.append(models.FieldCondition(
            key="allowed_groups", match=models.MatchAny(any=principal.groups)))
    # admin sees all roles/groups within tenant+clearance
    return models.Filter(must=must, should=None if "admin" in principal.roles else should)
