"""Seed demo data: public corpus (tenant-a) + multi-tenant/classification docs."""
from __future__ import annotations

import json
from pathlib import Path


def seed_demo(service, corpus_dir: str = "data/docs",
              rbac_path: str = "data/rbac/seed.json") -> dict:
    manifests = service.ingest_dir(corpus_dir, "tenant-a")
    rbac = []
    path = Path(rbac_path)
    if path.exists():
        for doc in json.loads(path.read_text()):
            rbac.append(service.ingest(**doc))
    return {"corpus": len(manifests), "rbac_docs": len(rbac)}
