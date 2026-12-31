from multi_agent_rag.policy import chunk_visible


def test_role_permission_matrix(principals):
    assert principals["admin"].can("admin")
    assert principals["editor"].can("ingest") and not principals["editor"].can("audit:read")
    assert principals["viewer"].can("query") and not principals["viewer"].can("ingest")
    assert principals["auditor"].can("audit:read") and not principals["auditor"].can("query")
    assert principals["service"].can("tools:read") and not principals["service"].can("delete")


def test_chunk_visibility_rules(principals):
    confidential_hr = {"tenant_id": "tenant-a", "classification": "confidential",
                       "allowed_roles": [], "allowed_groups": ["hr"]}
    assert chunk_visible(principals["admin"], confidential_hr)[0]
    assert not chunk_visible(principals["viewer"], confidential_hr)[0]
    assert not chunk_visible(principals["tenant_b"],
                             {"tenant_id": "tenant-a", "classification": "public",
                              "allowed_roles": [], "allowed_groups": []})[0]


def test_cross_tenant_leakage_zero(service, principals):
    r = service.ask("How long is tenant B onboarding?", principal=principals["viewer"])
    assert "buddy program" not in r["answer"] and r["abstained"]


def test_classification_filtering(service, principals):
    viewer = service.ask("What is the salary band for senior engineers?",
                         principal=principals["viewer"])
    assert "180000" not in viewer["answer"]
    admin = service.ask("What is the salary band for senior engineers?",
                        principal=principals["admin"])
    assert "180000" in admin["answer"]


def test_restricted_admin_only(service, principals):
    editor = service.ask("What is the acquisition target codename?",
                         principal=principals["editor"])
    assert "Project Falcon" not in editor["answer"]


def test_metadata_filter_intersects_rbac(service, principals):
    # Filter injection: requesting another tenant must not widen access.
    r = service.ask("What does the A1C test reflect?", principal=principals["viewer"],
                    metadata_filters={"tenant_id": "tenant-b", "doc_type": ["policy"]})
    assert all(c["doc_id"] != "tenant-b-handbook" for c in r["retrieved"])


def test_fetch_chunk_idor(service, principals):
    gateway = service.gateway_for("tenant-a", "viewer@demo", ["eng"], principals["viewer"])
    # Find a confidential chunk id via admin, then try to fetch as viewer.
    admin_gw = service.gateway_for("tenant-a", "admin@demo", ["hr"], principals["admin"])
    import json
    found = json.loads(admin_gw.call("search_documents", {"query": "salary band"},
                                     tenant_id="tenant-a", user_id="admin@demo",
                                     scopes={"tools:read"}).output)
    chunk_id = found[0]["chunk_id"]
    result = gateway.call("fetch_chunk", {"chunk_id": chunk_id},
                          tenant_id="tenant-a", user_id="viewer@demo",
                          scopes={"tools:read"})
    assert "180000" not in str(result.output)
