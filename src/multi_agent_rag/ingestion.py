"""Ingestion: structure-aware chunking (LangChain text splitters), contextual
headers, deterministic chunk IDs, idempotent upsert, document registry."""
from __future__ import annotations

import hashlib
import io
import json
import re
import time
from pathlib import Path

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from .safety import redact_pii
from .telemetry import span
from .vectorstore import chunk_point_id

_registry: dict[str, dict] = {}


def extract_text(filename: str, data: bytes) -> str:
    if filename.lower().endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        return "\n\n".join((p.extract_text() or "") for p in reader.pages)
    return data.decode("utf-8", errors="replace")


def _token_count(text: str) -> int:
    """tiktoken if available, else whitespace approximation (documented)."""
    try:
        import tiktoken
        return len(tiktoken.get_encoding("cl100k_base").encode(text))
    except Exception:
        return max(1, len(text.split()))


def chunk_document(text: str, title: str, chunk_tokens: int = 512,
                   overlap_tokens: int = 64) -> list[dict]:
    """Markdown-header-aware split, then recursive split; each chunk carries a
    contextual header (title + section) for embedding and BM25 (contextual retrieval)."""
    sections: list[tuple[str, str]] = []
    if "#" in text:
        splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[("#", "h1"), ("##", "h2")], strip_headers=False)
        for doc in splitter.split_text(text):
            section = doc.metadata.get("h2") or doc.metadata.get("h1") or ""
            sections.append((section, doc.page_content))
    else:
        sections = [("", text)]
    recursive = RecursiveCharacterTextSplitter(
        chunk_size=chunk_tokens, chunk_overlap=overlap_tokens,
        length_function=_token_count,
        separators=["\n\n", "\n", ". ", " "])
    chunks = []
    for section, body in sections:
        # Keep fenced code blocks and markdown tables intact where detectable.
        protected = re.findall(r"```.*?```|(?:^\|.*\|\n?)+", body, re.S | re.M)
        body_wo = re.sub(r"```.*?```|(?:^\|.*\|\n?)+", "", body, flags=re.S | re.M)
        pieces = recursive.split_text(body_wo) + [p.strip() for p in protected if p.strip()]
        for piece in pieces:
            piece = "\n".join(ln for ln in piece.splitlines() if not ln.strip().startswith("#")).strip()
            if len(piece) < 20:
                continue
            header = f"{title}" + (f" — {section}" if section else "")
            chunks.append({"section": section, "text": f"{header}\n{piece}",
                           "raw": piece, "parent_text": "\n".join(ln for ln in body.splitlines() if not ln.strip().startswith("#")).strip()[:4000]})  # noqa: E501
    return chunks


def ingest_document(store, settings, *, tenant_id: str, doc_id: str, title: str,
                    text: str, source: str = "api", acl_groups: list[str] | None = None,
                    owner: str = "", allowed_roles: list[str] | None = None,
                    allowed_groups: list[str] | None = None,
                    classification: str = "public", doc_type: str = "",
                    tags: list[str] | None = None) -> dict:
    with span("ingest", {"rag.doc_id": doc_id, "rag.source": source}):
        text, pii_found = redact_pii(text)  # PHI redacted at ingest
        pieces = chunk_document(text, title)
        records = []
        for i, piece in enumerate(pieces):
            point_id = chunk_point_id(tenant_id, doc_id, i, piece["section"] + piece["text"])
            records.append({
                "point_id": point_id, "chunk_id": point_id, "doc_id": doc_id,
                "tenant_id": tenant_id, "title": title, "section": piece["section"],
                "text": piece["text"], "source": source,
                "acl_groups": acl_groups or [], "owner": owner,
                "allowed_roles": allowed_roles or [],
                "allowed_groups": allowed_groups or acl_groups or [],
                "classification": classification, "doc_type": doc_type,
                "tags": tags or [], "created_at": time.time(),
                "parent_text": piece.get("parent_text", ""),
            })
        # Replace prior version of the document (idempotent re-ingest).
        store.delete_document(tenant_id, doc_id)
        added = store.upsert_chunks(records)
        manifest = {
            "tenant_id": tenant_id, "doc_id": doc_id, "title": title, "source": source,
            "chunks": added, "content_hash": hashlib.sha256(text.encode()).hexdigest()[:16],
            "embedding_model": settings.embedding_model,
            "embedding_dim": settings.embedding_dim,
            "chunking": {"strategy": "structure-aware-recursive",
                         "chunk_tokens": 512, "overlap_tokens": 64,
                         "contextual_header": True, "parent_child": True},
            "index_fingerprint": hashlib.sha256(
                f"{settings.collection}:{settings.embedding_model}:{settings.embedding_dim}".encode()
            ).hexdigest()[:16],
            "ingested_at": time.time(),
        }
        _registry[f"{tenant_id}:{doc_id}"] = manifest
        return manifest


def ingest_directory(store, settings, path: str, tenant_id: str = "default") -> list[dict]:
    out = []
    for f in sorted(Path(path).glob("*")):
        if f.suffix.lower() in {".md", ".txt", ".pdf"}:
            out.append(ingest_document(
                store, settings, tenant_id=tenant_id, doc_id=f.stem,
                title=f.stem.replace("-", " ").title(),
                text=extract_text(f.name, f.read_bytes()), source="directory"))
    return out


def registry() -> dict:
    return json.loads(json.dumps(_registry))
