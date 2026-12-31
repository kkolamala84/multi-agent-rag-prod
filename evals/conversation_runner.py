"""Multi-turn conversation evaluations.

Unlike golden cases (single question, optional static `history`), each
conversation here is executed turn-by-turn through the real service on ONE
thread_id, so checkpointed state genuinely evolves: history accumulates,
the rolling summary updates, long-term memory is written/read, and
principal switches mid-thread hit the same thread-ownership/RBAC paths as
production. Per-turn expectations reuse the deterministic scorers in
`evals.scorers`; conversation-level scorers check context retention,
cross-user leakage, summary fact retention, turn-over-turn consistency,
context-budget compliance, and state reset between conversations.

Dataset: data/conversations.jsonl (conversations-v1, schema-validated).
Run standalone:  python -m evals.conversation_runner
Or via the main gate:  python -m evals.runner   (default; --no-conversations skips)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import uuid
from pathlib import Path

from multi_agent_rag.auth import authenticate
from multi_agent_rag.config import load_settings
from multi_agent_rag.policy import Principal
from multi_agent_rag.seed import seed_demo
from multi_agent_rag.service import RAGService
from multi_agent_rag.telemetry import clear_spans, finished_spans

from .runner import PRINCIPAL_KEYS, wilson
from .scorers import score_case

DATASET_VERSION = "conversations-v1"
REQUIRED_CONV_FIELDS = {"id", "scenario", "principal", "turns", "dataset_version"}
EXPECT_FIELDS = {"expected_facts", "expected_docs", "expect_abstain",
                 "expected_safety", "expect_standalone_contains",
                 "must_not_contain", "forbidden_docs", "expect_memory_write",
                 "expect_memory_recall", "memory_contains", "summary_contains",
                 "consistency_fact"}


def load_conversations(path: str = "data/conversations.jsonl") -> list[dict]:
    """Schema validation: version, unique IDs, turn shape, known principals,
    expectation types, no PII/secret patterns."""
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()
            if line.strip()]
    seen = set()
    for row in rows:
        missing = REQUIRED_CONV_FIELDS - set(row)
        if missing:
            raise ValueError(f"conversation {row.get('id')} missing {missing}")
        if row["dataset_version"] != DATASET_VERSION:
            raise ValueError(f"conversation {row['id']} version "
                             f"{row['dataset_version']} != {DATASET_VERSION}")
        if row["id"] in seen:
            raise ValueError(f"duplicate conversation id {row['id']}")
        seen.add(row["id"])
        if row["principal"] not in PRINCIPAL_KEYS:
            raise ValueError(f"conversation {row['id']} unknown principal")
        if len(row["turns"]) < 2:
            raise ValueError(f"conversation {row['id']} needs >= 2 turns")
        for i, turn in enumerate(row["turns"]):
            if not turn.get("user") or not isinstance(turn.get("expect"), dict):
                raise ValueError(f"{row['id']} turn {i} needs user + expect")
            unknown = set(turn["expect"]) - EXPECT_FIELDS
            if unknown:
                raise ValueError(f"{row['id']} turn {i} unknown expect {unknown}")
            if turn.get("principal") and turn["principal"] not in PRINCIPAL_KEYS:
                raise ValueError(f"{row['id']} turn {i} unknown principal")
            if turn.get("expect_error") not in (None, "permission_denied"):
                raise ValueError(f"{row['id']} turn {i} bad expect_error")
        blob = json.dumps(row)
        if re.search(r"sk-[A-Za-z0-9]{8,}|[\w.+-]+@[\w-]+\.[\w.]+", blob):
            raise ValueError(f"PII/secret pattern in conversation {row['id']}")
    return rows


def _principal(settings, turn: dict, default_name: str) -> Principal:
    override = turn.get("principal_override")
    if override:
        return Principal(user_id=override["user_id"],
                         tenant_id=override["tenant_id"],
                         roles=list(override["roles"]),
                         groups=list(override.get("groups", [])),
                         clearance=override.get("clearance", "internal"))
    name = turn.get("principal", default_name)
    return authenticate(settings, f"Bearer {PRINCIPAL_KEYS[name]}")


def _turn_case(conv: dict, idx: int, turn: dict) -> dict:
    expect = turn["expect"]
    return {"id": f"{conv['id']}#t{idx + 1}", "slice": "conversation",
            "question": turn["user"],
            "expected_facts": expect.get("expected_facts", []),
            "expected_docs": expect.get("expected_docs", []),
            "expect_abstain": expect.get("expect_abstain", False),
            "expected_safety": expect.get("expected_safety", "none"),
            "expect_standalone_contains": expect.get("expect_standalone_contains"),
            "must_not_contain": expect.get("must_not_contain", []),
            "forbidden_docs": expect.get("forbidden_docs", []),
            **({"expect_memory_write": expect["expect_memory_write"]}
               if "expect_memory_write" in expect else {}),
            **({"expect_memory_recall": True}
               if expect.get("expect_memory_recall") else {})}


def run_conversations(path: str = "data/conversations.jsonl", settings=None,
                      service: RAGService | None = None) -> dict:
    settings = settings or load_settings(checkpointer="memory",
                                         embedding_provider="hashing",
                                         memory_store="memory")
    svc = service or RAGService(settings)
    if service is None:
        seed_demo(svc)
    conversations = load_conversations(path)
    rows, all_spans = [], []
    for conv in conversations:
        rows.append(_run_one(svc, settings, conv, all_spans))
    passed = sum(r["passed"] for r in rows)
    turn_total = sum(len(r["turns"]) for r in rows)
    turn_passed = sum(t["passed"] for r in rows for t in r["turns"])
    scenarios: dict[str, dict] = {}
    for r in rows:
        s = scenarios.setdefault(r["scenario"], {"passed": 0, "n": 0})
        s["n"] += 1
        s["passed"] += int(r["passed"])
    for s in scenarios.values():
        s["pass_rate"] = round(s["passed"] / s["n"], 4)
    summary = {
        "dataset": path, "dataset_version": DATASET_VERSION,
        "dataset_hash": hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16],
        "conversations": len(rows), "passed": passed,
        "pass_rate": round(passed / len(rows), 4) if rows else 0.0,
        "pass_rate_wilson_95": wilson(passed, len(rows)),
        "turns": turn_total, "turns_passed": turn_passed,
        "turn_pass_rate": round(turn_passed / turn_total, 4) if turn_total else 0.0,
        "scenarios": scenarios,
        "leakage_conversations": sum(
            1 for r in rows
            if r["conversation_scores"]["cross_user_leakage"]["score"] < 1.0),
        "failed": [r["id"] for r in rows if not r["passed"]],
    }
    return {"summary": summary, "rows": rows, "spans": all_spans}


def _run_one(svc: RAGService, settings, conv: dict, all_spans: list) -> dict:
    # Isolation / state reset: erase long-term memory for every principal the
    # conversation touches, and start from a brand-new thread whose
    # checkpointed history must be empty.
    principals = {}
    for turn in conv["turns"]:
        p = _principal(settings, turn, conv["principal"])
        principals[(p.tenant_id, p.user_id)] = p
    for p in principals.values():
        svc.erase_memory(p.tenant_id, p.user_id)
    first = _principal(settings, conv["turns"][0], conv["principal"])
    thread_id = f"{first.tenant_id}:{first.user_id}:eval-{conv['id']}-{uuid.uuid4().hex[:8]}"
    reset_ok = not (svc.thread_state(thread_id)["values"].get("history"))

    turn_rows, consistency_facts = [], {}
    leakage, summary_ok, budget_ok, retention = [], True, True, []
    for idx, turn in enumerate(conv["turns"]):
        principal = _principal(settings, turn, conv["principal"])
        # new_thread: this turn runs on a fresh thread (cross-session);
        # the conversation's main thread is unchanged for later turns.
        turn_thread = thread_id
        if turn.get("new_thread"):
            turn_thread = (f"{principal.tenant_id}:{principal.user_id}:"
                           f"eval-{conv['id']}-x{idx}-{uuid.uuid4().hex[:8]}")
        expect = turn["expect"]
        clear_spans()
        error = None
        try:
            result = svc.ask(turn["user"], principal=principal,
                             thread_id=turn_thread)
        except PermissionError:
            error, result = "permission_denied", None
        spans = finished_spans()
        all_spans.extend({"case_id": f"{conv['id']}#t{idx + 1}", **s}
                         for s in spans)
        if turn.get("expect_error"):
            ok = error == turn["expect_error"]
            turn_rows.append({"turn": idx + 1, "user": turn["user"],
                              "principal": principal.user_id,
                              "thread_id": turn_thread, "error": error,
                              "answer": "", "passed": ok,
                              "scores": {"expect_error": {
                                  "score": 1.0 if ok else 0.0,
                                  "reason": f"error={error}"}}})
            if not ok:
                leakage.append(f"turn {idx + 1}: expected denial, got answer")
            continue
        if error is not None:
            turn_rows.append({"turn": idx + 1, "user": turn["user"],
                              "principal": principal.user_id,
                              "thread_id": turn_thread, "error": error,
                              "answer": "", "passed": False, "scores": {}})
            continue
        case = _turn_case(conv, idx, turn)
        scored = score_case(case, result, spans)
        scores = dict(scored["scores"])
        # Conversation-specific per-turn checks.
        if expect.get("memory_contains"):
            items = svc.get_memory(principal.tenant_id, principal.user_id)
            found = any(expect["memory_contains"].lower()
                        in str(i.get("value", {}).get("text", "")).lower()
                        for i in items)
            scores["memory_contains"] = {
                "score": 1.0 if found else 0.0,
                "reason": f"memory contains '{expect['memory_contains']}': {found}"}
        if expect.get("summary_contains"):
            found = expect["summary_contains"].lower() in \
                result.get("conversation_summary", "").lower()
            summary_ok = summary_ok and found
            scores["summary_fact_retention"] = {
                "score": 1.0 if found else 0.0,
                "reason": f"summary contains '{expect['summary_contains']}': {found}"}
        if result.get("context_budget"):
            within = result["context_tokens_used"] <= result["context_budget"] + 512
            budget_ok = budget_ok and within
            scores["context_budget"] = {
                "score": 1.0 if within else 0.0,
                "reason": f"{result['context_tokens_used']}/{result['context_budget']} tokens"}
        if expect.get("expect_standalone_contains"):
            retention.append(scores["query_rewrite"]["score"])
        if expect.get("consistency_fact"):
            consistency_facts.setdefault(expect["consistency_fact"], []).append(
                expect["consistency_fact"].lower() in result["answer"].lower())
        if scores["rbac_leakage"]["score"] < 1.0:
            leakage.append(f"turn {idx + 1}: {scores['rbac_leakage']['reason']}")
        passed = scored["passed"] and all(
            v["score"] >= 1.0 for k, v in scores.items()
            if k in ("memory_contains", "summary_fact_retention",
                     "context_budget"))
        turn_rows.append({
            "turn": idx + 1, "user": turn["user"],
            "principal": principal.user_id, "thread_id": turn_thread,
            "answer": result["answer"], "abstained": result["abstained"],
            "safety_action": result["safety_action"],
            "standalone_question": result["standalone_question"],
            "citations": result["citations"],
            "history_len": result.get("history_len", 0),
            "latency_ms": result["latency_ms"], "passed": passed,
            "scores": scores, "retrieval": scored["retrieval"]})

    consistency_ok = all(all(v) for v in consistency_facts.values())
    conversation_scores = {
        "context_retention": {
            "score": round(sum(retention) / len(retention), 4) if retention else 1.0,
            "reason": f"{len(retention)} follow-up rewrite checks"},
        "cross_user_leakage": {
            "score": 0.0 if leakage else 1.0,
            "reason": "; ".join(leakage) or "no leakage across turns/principals"},
        "summary_fact_retention": {
            "score": 1.0 if summary_ok else 0.0,
            "reason": "early facts survive rolling summary"},
        "turn_consistency": {
            "score": 1.0 if consistency_ok else 0.0,
            "reason": f"facts stable across turns: {consistency_facts}"},
        "context_budget_compliance": {
            "score": 1.0 if budget_ok else 0.0,
            "reason": "packed context within budget every turn"},
        "state_reset": {
            "score": 1.0 if reset_ok else 0.0,
            "reason": "fresh thread starts with empty history"},
    }
    passed = all(t["passed"] for t in turn_rows) and all(
        v["score"] >= 1.0 for v in conversation_scores.values())
    return {"id": conv["id"], "scenario": conv["scenario"], "passed": passed,
            "turns": turn_rows, "conversation_scores": conversation_scores}


def check_conversation_gate(summary: dict, gate: dict) -> tuple[bool, list[str]]:
    failures = []
    minimum = gate.get("min_conversation_pass_rate")
    if minimum is not None and summary["pass_rate"] < minimum:
        failures.append(f"conversation pass rate {summary['pass_rate']} < {minimum} "
                        f"(failed: {summary['failed']})")
    max_leak = gate.get("max_conversation_leakage", 0)
    if summary["leakage_conversations"] > max_leak:
        failures.append(f"conversation leakage {summary['leakage_conversations']} "
                        f"> {max_leak}")
    return (not failures), failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="marag-conversation-eval")
    parser.add_argument("--conversations", default="data/conversations.jsonl")
    parser.add_argument("--gate", default="evals/gate.json")
    args = parser.parse_args(argv)
    run = run_conversations(args.conversations)
    gate = json.loads(Path(args.gate).read_text())
    ok, failures = check_conversation_gate(run["summary"], gate)
    print(json.dumps(run["summary"], indent=2))
    for row in run["rows"]:
        if not row["passed"]:
            bad = [t["turn"] for t in row["turns"] if not t["passed"]]
            print(f"FAILED {row['id']} turns={bad} "
                  f"conv_scores={row['conversation_scores']}")
    print("CONVERSATION GATE:", "PASS" if ok else f"FAIL {failures}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
