from multi_agent_rag.config import load_settings
from multi_agent_rag.seed import seed_demo
from multi_agent_rag.service import RAGService


def test_crash_resume_no_duplicate_tool_effect(settings, principals):
    """Kill the graph mid-run (generator crashes once), resume from checkpoint;
    the calculator tool must not execute twice (idempotency)."""
    calls = {"generator": 0}

    def fault(node, state):
        if node == "generator":
            calls["generator"] += 1
            if calls["generator"] == 1:
                raise RuntimeError("simulated crash")

    svc = RAGService(load_settings(checkpointer="memory",
                                   embedding_provider="hashing"),
                     fault_injector=fault)
    seed_demo(svc)
    thread = "tenant-a:viewer@demo:crash-test"
    try:
        svc.ask("What is 40 + 2?", principal=principals["viewer"], thread_id=thread)
        raise AssertionError("expected crash")
    except RuntimeError:
        pass
    audit_before = len([a for a in svc.audit_log if a["tool"] == "calculator"])
    result = svc.resume(thread)
    audit_after = len([a for a in svc.audit_log if a["tool"] == "calculator"])
    assert result["answer"].strip() == "42.0"
    assert audit_after == audit_before  # tool not re-executed on resume


def test_thread_state_checkpointed(service, principals):
    r = service.ask("What is normal blood pressure?", principal=principals["viewer"])
    state = service.thread_state(r["thread_id"])
    assert state["values"].get("status") in {"answered", "abstained"}
