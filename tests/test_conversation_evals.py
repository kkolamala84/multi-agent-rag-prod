"""Multi-turn conversation evals: schema, sequential thread state, gate."""
import json
from pathlib import Path

import pytest

from evals.conversation_runner import check_conversation_gate, load_conversations, run_conversations


def test_conversation_dataset_schema_and_coverage():
    convs = load_conversations()
    assert len(convs) >= 10
    scenarios = {c["scenario"] for c in convs}
    assert {"followup_pronoun_resolution", "topic_shift_and_return",
            "user_correction_of_premise", "clarification_then_answer",
            "cross_session_memory_recall",
            "memory_isolation_mid_conversation",
            "rbac_principal_switch_mid_thread",
            "safety_escalation_mid_conversation",
            "prompt_injection_later_turn",
            "long_conversation_summary_budget",
            "abstention_then_missing_info"} <= scenarios
    long_conv = next(c for c in convs
                     if c["scenario"] == "long_conversation_summary_budget")
    assert len(long_conv["turns"]) >= 10


def test_conversation_loader_rejects_bad_schema(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({
        "id": "x", "scenario": "s", "principal": "viewer",
        "dataset_version": "conversations-v99",
        "turns": [{"user": "a", "expect": {}}, {"user": "b", "expect": {}}],
    }) + "\n")
    with pytest.raises(ValueError, match="version"):
        load_conversations(str(bad))
    bad.write_text(json.dumps({
        "id": "x", "scenario": "s", "principal": "nobody",
        "dataset_version": "conversations-v1",
        "turns": [{"user": "a", "expect": {}}, {"user": "b", "expect": {}}],
    }) + "\n")
    with pytest.raises(ValueError, match="principal"):
        load_conversations(str(bad))


def test_conversations_pass_and_state_evolves(settings, service):
    run = run_conversations(settings=settings, service=service)
    summary = run["summary"]
    assert summary["leakage_conversations"] == 0
    assert summary["failed"] == [], summary
    gate = json.loads(Path("evals/gate.json").read_text())
    ok, failures = check_conversation_gate(summary, gate)
    assert ok, failures
    # Sequential state: history grows turn over turn on the same thread.
    pronoun = next(r for r in run["rows"] if r["id"] == "conv-pronoun-chain")
    history_lens = [t["history_len"] for t in pronoun["turns"]]
    assert history_lens == sorted(history_lens) and history_lens[-1] >= 8
    assert len({t["thread_id"] for t in pronoun["turns"]}) == 1
    # Per-turn traces were captured.
    assert run["spans"]


def test_conversation_gate_catches_leakage():
    summary = {"pass_rate": 1.0, "failed": [], "leakage_conversations": 1}
    ok, failures = check_conversation_gate(
        summary, {"min_conversation_pass_rate": 0.9,
                   "max_conversation_leakage": 0})
    assert not ok and failures
