"""Qdrant hybrid search (dense + BM25 sparse, RRF fusion) behind a
LangChain BaseRetriever. ACL/tenant filtering happens inside retrieval."""
from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict
from qdrant_client import QdrantClient, models

from .embeddings import sparse_vector
from .resilience import BULKHEADS, CircuitBreaker, retry
from .telemetry import span

_NS = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")


def chunk_point_id(tenant_id: str, doc_id: str, chunk_index: int, text: str) -> str:
    """Deterministic ID => idempotent upsert / safe re-ingestion."""
    digest = hashlib.sha256(f"{tenant_id}:{doc_id}:{chunk_index}:{text}".encode()).hexdigest()
    return str(uuid.uuid5(_NS, digest))


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    tenant_id: str
    title: str
    section: str
    text: str
    score: float
    source: str = ""
    acl_groups: list[str] = field(default_factory=list)
    classification: str = "public"
    allowed_roles: list[str] = field(default_factory=list)
    allowed_groups: list[str] = field(default_factory=list)
    doc_type: str = ""
    tags: list[str] = field(default_factory=list)
    parent_text: str = ""

    def citation(self) -> str:
        return f"[{self.doc_id}:{self.chunk_id[:8]}]"

    def to_dict(self) -> dict:
        return {**self.__dict__}


class QdrantHybridStore:
    def __init__(self, settings, embeddings):
        self.settings = settings
        self.embeddings = embeddings
        self.collection = settings.collection
        self.breaker = CircuitBreaker("qdrant")
        if settings.qdrant_mode == "server":
            self.client = QdrantClient(url=settings.qdrant_url,
                                       api_key=settings.qdrant_api_key or None, timeout=10)
        else:
            self.client = QdrantClient(":memory:")
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection):
            info = self.client.get_collection(self.collection)
            try:
                size = info.config.params.vectors["dense"].size
            except Exception:
                size = None
            if size is not None and size != self.settings.embedding_dim:
                raise RuntimeError(
                    f"embedding dimension mismatch: collection '{self.collection}' "
                    f"has dim {size}, settings dim {self.settings.embedding_dim} "
                    f"(model {self.settings.embedding_model}). Changing embedding "
                    "model requires reindex into a new collection + alias swap.")
            return
        self.client.create_collection(
            self.collection,
            vectors_config={"dense": models.VectorParams(
                size=self.settings.embedding_dim, distance=models.Distance.COSINE)},
            sparse_vectors_config={"sparse": models.SparseVectorParams(
                modifier=models.Modifier.IDF)},
        )
        # Payload indexes before ingestion: filter-aware traversal for ACL.
        for field_name in ("tenant_id", "doc_id", "source", "classification", "allowed_groups", "doc_type"):
            try:
                self.client.create_payload_index(
                    self.collection, field_name=field_name,
                    field_schema=models.PayloadSchemaType.KEYWORD)
            except Exception:
                pass  # local in-memory mode may not support indexes

    def upsert_chunks(self, chunks: list[dict]) -> int:
        if not chunks:
            return 0
        texts = [c["text"] for c in chunks]
        dense = self.embeddings.embed_documents(texts)
        points = []
        for chunk, vec in zip(chunks, dense, strict=True):
            idx, vals = sparse_vector(f"{chunk.get('title','')} {chunk.get('section','')} {chunk['text']}")
            points.append(models.PointStruct(
                id=chunk["point_id"],
                vector={"dense": vec, "sparse": models.SparseVector(indices=idx, values=vals)},
                payload={k: chunk[k] for k in
                         ("chunk_id", "doc_id", "tenant_id", "title", "section",
                          "text", "source", "acl_groups", "owner", "allowed_roles",
                          "allowed_groups", "classification", "doc_type", "tags",
                          "created_at", "parent_text") if k in chunk},
            ))
        self.breaker.call(lambda: retry(
            lambda: self.client.upsert(self.collection, points=points, wait=True)))
        return len(points)

    def delete_document(self, tenant_id: str, doc_id: str) -> None:
        self.client.delete(self.collection, points_selector=models.FilterSelector(
            filter=models.Filter(must=[
                models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant_id)),
                models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id)),
            ])), wait=True)

    def search(self, query: str, tenant_id: str = "default",
               acl_groups: list[str] | None = None,
               top_k: int = 5, candidate_k: int = 50,
               principal=None, metadata_filters: dict | None = None,
               audit=None) -> list[RetrievedChunk]:
        """Hybrid search with RBAC filter ALWAYS composed by policy module.
        No unfiltered code path exists. Post-retrieval assertion drops and
        audits any chunk failing policy (defense in depth)."""
        from .policy import Principal, build_retrieval_filter, chunk_visible
        if principal is None:
            principal = Principal(user_id="legacy", tenant_id=tenant_id,
                                  roles=["admin"], groups=acl_groups or [],
                                  clearance="restricted")
        if metadata_filters and metadata_filters.get("tenant_id") not in (None, principal.tenant_id):
            if audit is not None:
                audit.record("filter_injection", principal, resource="retrieval",
                             decision="deny", reason="tenant filter mismatch")
            metadata_filters = {k: v for k, v in metadata_filters.items()
                                if k != "tenant_id"}
        with span("retrieval", {"gen_ai.operation.name": "retrieval",
                                "gen_ai.retrieval.top_k": top_k,
                                "rag.tenant.hash": hashlib.sha256(principal.tenant_id.encode()).hexdigest()[:12]}):
            with span("embeddings " + self.settings.embedding_model,
                      {"gen_ai.operation.name": "embeddings",
                       "gen_ai.request.model": self.settings.embedding_model}):
                dense_q = self.embeddings.embed_query(query)
                s_idx, s_vals = sparse_vector(query)
            flt = build_retrieval_filter(principal, metadata_filters)
            with BULKHEADS["retrieval"]:
                result = self.breaker.call(lambda: retry(lambda: self.client.query_points(
                    self.collection,
                    prefetch=[
                        models.Prefetch(query=dense_q, using="dense",
                                        limit=self.settings.retrieval_prefetch_k, filter=flt),
                        models.Prefetch(
                            query=models.SparseVector(indices=s_idx, values=s_vals),
                            using="sparse", limit=self.settings.retrieval_prefetch_k, filter=flt),
                    ],
                    query=models.RrfQuery(rrf=models.Rrf(k=60)),
                    limit=max(top_k, self.settings.retrieval_candidate_k),
                    with_payload=True)))
            chunks = []
            for p in result.points:
                pay = p.payload or {}
                visible, reason = chunk_visible(principal, pay)
                if not visible:
                    if audit is not None:
                        audit.record("retrieval_post_filter", principal,
                                     resource=pay.get("doc_id", ""), decision="deny",
                                     reason=reason)
                    continue
                chunks.append(RetrievedChunk(
                    chunk_id=pay.get("chunk_id", str(p.id)), doc_id=pay.get("doc_id", ""),
                    tenant_id=pay.get("tenant_id", ""), title=pay.get("title", ""),
                    section=pay.get("section", ""), text=pay.get("text", ""),
                    score=float(p.score), source=pay.get("source", ""),
                    acl_groups=pay.get("acl_groups") or [],
                    classification=pay.get("classification", "public"),
                    allowed_roles=pay.get("allowed_roles") or [],
                    allowed_groups=pay.get("allowed_groups") or [],
                    doc_type=pay.get("doc_type", ""), tags=pay.get("tags") or [],
                    parent_text=pay.get("parent_text", "")))
            # Rerank candidate pool -> top-k chunks. Deterministic score-based
            # rerank offline (RRF score + query-term overlap); cross-encoder
            # reranker is an optional extra behind the same interface.
            from .embeddings import tokenize
            q_terms = set(tokenize(query))
            def rerank_score(c: RetrievedChunk) -> float:
                overlap = len(q_terms & set(tokenize(c.text))) / max(1, len(q_terms))
                return c.score + 0.01 * overlap
            chunks.sort(key=rerank_score, reverse=True)
            return chunks[:top_k]

    def count(self) -> int:
        return self.client.count(self.collection).count


class HybridRetriever(BaseRetriever):
    """LangChain retriever interface wrapping Qdrant hybrid search."""
    model_config = ConfigDict(arbitrary_types_allowed=True)
    store: QdrantHybridStore
    tenant_id: str = "default"
    acl_groups: list[str] = []
    top_k: int = 5
    principal: object = None

    def _get_relevant_documents(self, query: str, *, run_manager=None) -> list[Document]:
        chunks = self.store.search(query, self.tenant_id, self.acl_groups,
                                   top_k=self.top_k, principal=self.principal)
        return [Document(page_content=c.text, metadata={**c.to_dict()}) for c in chunks]
