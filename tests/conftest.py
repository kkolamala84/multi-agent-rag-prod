import pytest

from multi_agent_rag.auth import authenticate
from multi_agent_rag.config import load_settings
from multi_agent_rag.seed import seed_demo
from multi_agent_rag.service import RAGService


@pytest.fixture(scope="module")
def settings():
    return load_settings(checkpointer="memory", embedding_provider="hashing",
                         memory_store="memory")


@pytest.fixture(scope="module")
def service(settings):
    svc = RAGService(settings)
    seed_demo(svc)
    return svc


@pytest.fixture(scope="module")
def principals(settings):
    return {name: authenticate(settings, f"Bearer {key}") for name, key in {
        "admin": "dev-admin-key", "editor": "dev-editor-key",
        "viewer": "dev-viewer-key", "auditor": "dev-auditor-key",
        "service": "dev-service-key", "tenant_b": "dev-tenant-b-key"}.items()}
