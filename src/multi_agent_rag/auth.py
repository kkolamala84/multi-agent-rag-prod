"""Identity: API keys -> Principal (dev/local); JWT validation path for prod
(HS256 secret or JWKS). Principal is derived ONLY from auth — never body/query."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time

from .policy import ROLE_CLEARANCE, Principal

# Dev-only demo principals. Override via MARAG_API_KEYS_JSON in any real deploy.
DEV_KEYS = {
    "dev-admin-key": {"user_id": "admin@demo", "tenant_id": "tenant-a",
                      "roles": ["admin"], "groups": ["eng", "hr"], "clearance": "restricted"},
    "dev-editor-key": {"user_id": "editor@demo", "tenant_id": "tenant-a",
                       "roles": ["editor"], "groups": ["eng"], "clearance": "confidential"},
    "dev-viewer-key": {"user_id": "viewer@demo", "tenant_id": "tenant-a",
                       "roles": ["viewer"], "groups": ["eng"], "clearance": "internal"},
    "dev-auditor-key": {"user_id": "auditor@demo", "tenant_id": "tenant-a",
                        "roles": ["auditor"], "groups": [], "clearance": "internal"},
    "dev-service-key": {"user_id": "mcp-service", "tenant_id": "tenant-a",
                        "roles": ["service"], "groups": [], "clearance": "internal"},
    "dev-tenant-b-key": {"user_id": "viewer@tenant-b", "tenant_id": "tenant-b",
                         "roles": ["viewer"], "groups": ["eng"], "clearance": "internal"},
}


def _principal_from_claims(claims: dict) -> Principal:
    roles = claims.get("roles") or ["viewer"]
    clearance = claims.get("clearance") or max(
        (ROLE_CLEARANCE.get(r, "internal") for r in roles),
        key=lambda c: ["public", "internal", "confidential", "restricted"].index(c))
    return Principal(user_id=claims.get("user_id") or claims.get("sub", "anonymous"),
                     tenant_id=claims.get("tenant_id", "default"),
                     roles=list(roles), groups=list(claims.get("groups") or []),
                     clearance=clearance)


def principal_from_api_key(settings, token: str) -> Principal | None:
    keys = dict(DEV_KEYS) if settings.env == "dev" else {}
    if getattr(settings, "api_keys_json", ""):
        try:
            keys.update(json.loads(settings.api_keys_json))
        except Exception:
            pass
    for key, claims in keys.items():
        if hmac.compare_digest(token, key):
            return _principal_from_claims(claims)
    # Legacy single-key config -> admin on default tenant (local only).
    for key in settings.api_key_set():
        if hmac.compare_digest(token, key):
            return Principal("local-admin", "default", ["admin"], [], "restricted")
    return None


def _b64url(data: str) -> bytes:
    return base64.urlsafe_b64decode(data + "=" * (-len(data) % 4))


def principal_from_jwt(settings, token: str) -> Principal | None:
    """Validate JWT: HS256 with MARAG_JWT_SECRET, or RS256 via JWKS URL.
    Claims -> principal (sub, tenant_id, roles, groups, clearance)."""
    try:
        header_b64, payload_b64, sig_b64 = token.split(".")
        header = json.loads(_b64url(header_b64))
        claims = json.loads(_b64url(payload_b64))
        if claims.get("exp", 0) < time.time():
            return None
        if header.get("alg") == "HS256" and getattr(settings, "jwt_secret", ""):
            expected = hmac.new(settings.jwt_secret.encode(),
                                f"{header_b64}.{payload_b64}".encode(),
                                hashlib.sha256).digest()
            if not hmac.compare_digest(expected, _b64url(sig_b64)):
                return None
            return _principal_from_claims(claims)
        if header.get("alg") == "RS256" and getattr(settings, "jwt_jwks_url", ""):
            # JWKS verification via PyJWT if installed (prod extra).
            import jwt
            from jwt import PyJWKClient
            signing_key = PyJWKClient(settings.jwt_jwks_url).get_signing_key_from_jwt(token)
            verified = jwt.decode(token, signing_key.key, algorithms=["RS256"],
                                  options={"verify_aud": False})
            return _principal_from_claims(verified)
    except Exception:
        return None
    return None


def authenticate(settings, authorization: str) -> Principal | None:
    token = authorization.removeprefix("Bearer ").strip()
    if not token:
        return None
    if token.count(".") == 2:
        principal = principal_from_jwt(settings, token)
        if principal:
            return principal
    return principal_from_api_key(settings, token)
