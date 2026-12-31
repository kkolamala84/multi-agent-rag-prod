"""LangChain Embeddings interface: deterministic hashing default (offline),
sentence-transformers optional. Sparse BM25 vectors computed locally."""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

from langchain_core.embeddings import Embeddings

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _hash_index(token: str, dim: int) -> int:
    return int(hashlib.sha256(token.encode()).hexdigest()[:8], 16) % dim


class HashingEmbeddings(Embeddings):
    """Deterministic bag-of-words hashing embedder. No API key, fully offline;
    swap for a real model in prod via MARAG_EMBEDDING_PROVIDER."""

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in tokenize(text):
            vec[_hash_index(tok, self.dim)] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def build_embeddings(settings) -> Embeddings:
    """Default: BAAI/bge-small-en-v1.5 (384-dim, local, offline after first
    download). Hashing = zero-download CI/test fallback. OpenAI optional.
    If sentence-transformers is unavailable, fall back to hashing with a
    loud warning rather than failing startup (documented degradation)."""
    import logging
    log = logging.getLogger("multi_agent_rag.embeddings")
    if settings.embedding_provider == "sentence-transformers":
        try:
            from sentence_transformers import SentenceTransformer

            class _ST(Embeddings):
                def __init__(self, model):
                    self.model = SentenceTransformer(model)
                def embed_documents(self, texts):
                    return self.model.encode(texts, normalize_embeddings=True).tolist()
                def embed_query(self, text):
                    return self.model.encode([text], normalize_embeddings=True)[0].tolist()
            return PrefixEmbeddings(_ST(settings.embedding_model), settings.embedding_model)
        except Exception as exc:
            log.warning("sentence-transformers unavailable (%s); falling back to "
                        "hashing embedder — semantic quality reduced", exc)
            return HashingEmbeddings(dim=settings.embedding_dim)
    if settings.embedding_provider == "openai":
        from langchain_openai import OpenAIEmbeddings  # prod extra
        return OpenAIEmbeddings(model=settings.embedding_model,
                                api_key=settings.llm_api_key)
    return HashingEmbeddings(dim=settings.embedding_dim)


SPARSE_DIM = 2 ** 18


def sparse_vector(text: str) -> tuple[list[int], list[float]]:
    """BM25-style sparse vector: hashed term indices, tf values.
    Qdrant applies IDF via Modifier.IDF on the sparse vector config."""
    counts = Counter(tokenize(text))
    indices, values = [], []
    for tok, tf in counts.items():
        indices.append(_hash_index(tok, SPARSE_DIM))
        values.append(1.0 + math.log(tf))
    return indices, values


class PrefixEmbeddings(Embeddings):
    """Model-family query/passage prefixes (bge instruction, e5 query:/passage:)."""

    def __init__(self, inner: Embeddings, model_name: str):
        self.inner = inner
        self.model_name = model_name

    def _prefixes(self) -> tuple[str, str]:
        name = self.model_name.lower()
        if "bge" in name:
            return ("Represent this sentence for searching relevant passages: ", "")
        if "e5" in name:
            return ("query: ", "passage: ")
        return ("", "")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        _, passage = self._prefixes()
        return self.inner.embed_documents([passage + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        query, _ = self._prefixes()
        return self.inner.embed_query(query + text)
