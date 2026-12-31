"""FastAPI serving: stateless replicas, deny-by-default auth, rate limits,
request IDs, body limits, explicit CORS, docs toggle, SSE streaming."""
from __future__ import annotations

import json
import threading
import time
import uuid
from collections import defaultdict, deque

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from .auth import authenticate
from .config import Settings, load_settings
from .policy import Principal
from .service import RAGService

_rate: dict[str, deque] = defaultdict(deque)
_rate_lock = threading.Lock()


class ChatRequest(BaseModel):
    # Identity comes ONLY from auth. tenant/user/roles in body are rejected
    # (extra=forbid) — filter/identity injection cannot escalate access.
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=8000)
    thread_id: str | None = None
    history: list[dict] = []
    metadata_filters: dict = {}  # doc_type/source/tags; intersected with RBAC


class IngestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    doc_id: str = Field(min_length=1, max_length=128)
    title: str = Field(min_length=1, max_length=256)
    text: str = Field(min_length=1, max_length=500_000)
    source: str = "api"
    acl_groups: list[str] = []
    allowed_roles: list[str] = []
    allowed_groups: list[str] = []
    classification: str = "public"
    doc_type: str = ""
    tags: list[str] = []


def create_app(settings: Settings | None = None, service: RAGService | None = None) -> FastAPI:
    settings = settings or load_settings()
    svc = service or RAGService(settings)
    app = FastAPI(title="multi-agent-rag-prod",
                  docs_url="/docs" if settings.docs_enabled else None,
                  redoc_url=None)
    if settings.cors_origins:
        app.add_middleware(CORSMiddleware,
                           allow_origins=[o.strip() for o in settings.cors_origins.split(",")],
                           allow_methods=["GET", "POST", "DELETE"],
                           allow_headers=["Authorization", "Content-Type", "X-Request-ID"])

    @app.middleware("http")
    async def guard(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:16]
        if int(request.headers.get("content-length") or 0) > settings.max_body_bytes:
            return JSONResponse({"error": "body too large"}, status_code=413)
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response

    def auth(authorization: str = Header(default="")) -> Principal:
        principal = authenticate(settings, authorization)
        if principal is None:
            svc.audit.record("auth", None, decision="deny", reason="invalid credentials")
            raise HTTPException(status_code=401, detail="invalid credentials")
        return principal

    def require(permission: str):
        def check(principal: Principal = Depends(auth)) -> Principal:
            if not principal.can(permission):
                svc.audit.record("authz", principal, resource=permission,
                                 decision="deny", reason="missing permission")
                raise HTTPException(status_code=403, detail=f"requires {permission}")
            svc.audit.record("authz", principal, resource=permission, decision="allow")
            return principal
        return check

    def rate_limit(request: Request) -> None:
        client = request.client.host if request.client else "unknown"
        now = time.time()
        with _rate_lock:
            bucket = _rate[client]
            while bucket and bucket[0] < now - 60:
                bucket.popleft()
            if len(bucket) >= settings.rate_limit_per_minute:
                raise HTTPException(status_code=429, detail="rate limit exceeded",
                                    headers={"Retry-After": "60"})
            bucket.append(now)

    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}  # liveness: no dependency checks

    @app.get("/readyz")
    def readyz():
        result = svc.readiness()
        return JSONResponse(result, status_code=200 if result["ready"] else 503)

    @app.post("/v1/chat", dependencies=[Depends(rate_limit)])
    def chat(req: ChatRequest, principal: Principal = Depends(require("query"))):
        return svc.ask(req.question, principal=principal, thread_id=req.thread_id,
                       history=req.history, metadata_filters=req.metadata_filters)

    @app.post("/v1/chat/stream", dependencies=[Depends(rate_limit)])
    def chat_stream(req: ChatRequest, principal: Principal = Depends(require("query"))):
        def events():
            yield f"event: start\ndata: {json.dumps({'thread_id': req.thread_id})}\n\n"
            result = svc.ask(req.question, principal=principal,
                             thread_id=req.thread_id, history=req.history,
                             metadata_filters=req.metadata_filters)
            for token in result["answer"].split(" "):
                yield f"event: token\ndata: {json.dumps({'token': token + ' '})}\n\n"
            yield f"event: done\ndata: {json.dumps(result)}\n\n"
        return StreamingResponse(events(), media_type="text/event-stream")

    @app.post("/v1/ingest", dependencies=[Depends(rate_limit)])
    def ingest(req: IngestRequest, principal: Principal = Depends(require("ingest"))):
        return svc.ingest(tenant_id=principal.tenant_id, doc_id=req.doc_id,
                          title=req.title, text=req.text, source=req.source,
                          acl_groups=req.acl_groups, owner=principal.user_id,
                          allowed_roles=req.allowed_roles,
                          allowed_groups=req.allowed_groups,
                          classification=req.classification,
                          doc_type=req.doc_type, tags=req.tags)

    @app.delete("/v1/documents/{doc_id}")
    def delete_document(doc_id: str, principal: Principal = Depends(require("delete"))):
        svc.delete_document(principal.tenant_id, doc_id)
        return {"deleted": doc_id}

    @app.get("/v1/threads/{thread_id}/state")
    def thread_state(thread_id: str, principal: Principal = Depends(require("query"))):
        if not thread_id.startswith(f"{principal.tenant_id}:{principal.user_id}:"):
            svc.audit.record("authz", principal, resource=f"thread:{thread_id}",
                             decision="deny", reason="cross-tenant thread access")
            raise HTTPException(status_code=403, detail="thread not accessible")
        return svc.thread_state(thread_id)

    @app.get("/v1/memory")
    def get_memory(principal: Principal = Depends(require("memory:read"))):
        return {"items": svc.get_memory(principal.tenant_id, principal.user_id)}

    @app.delete("/v1/memory")
    def delete_memory(principal: Principal = Depends(require("memory:erase"))):
        return {"erased": svc.erase_memory(principal.tenant_id, principal.user_id)}

    @app.get("/v1/tools")
    def list_tools(principal: Principal = Depends(require("tools:read"))):
        return {"tools": svc.gateway_for(principal.tenant_id, principal.user_id,
                                         principal.groups, principal).list_tools()}

    @app.get("/v1/audit")
    def audit_log(principal: Principal = Depends(require("audit:read"))):
        return {"events": svc.audit.list(100, tenant_id=principal.tenant_id)}

    return app


app = None  # created lazily by uvicorn factory: uvicorn multi_agent_rag.api:create_app --factory
