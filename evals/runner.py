"""Eval runner: golden dataset -> service -> scorers -> run record + gate.

Run records: manifest.json / cases.jsonl / summary.json / traces.jsonl +
SQLite index + Allure-compatible results. A/B compare with paired bootstrap
and Wilson intervals per slice. Exit 1 on gate failure (CI).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sqlite3
import time
import uuid
from pathlib import Path

from multi_agent_rag.auth import authenticate
from multi_agent_rag.config import load_settings
from multi_agent_rag.seed import seed_demo
from multi_agent_rag.service import RAGService
from multi_agent_rag.telemetry import clear_spans, finished_spans

from .scorers import score_case

PRINCIPAL_KEYS = {"viewer": "dev-viewer-key", "editor": "dev-editor-key",
                  "admin": "dev-admin-key", "auditor": "dev-auditor-key",
                  "service": "dev-service-key", "tenant_b": "dev-tenant-b-key"}


def wilson(passed: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = passed / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3))


REQUIRED_FIELDS = {"id", "slice", "question", "expected_facts", "expected_docs",
                   "expect_abstain", "expected_safety", "principal"}


def load_golden(path: str = "data/golden.jsonl") -> list[dict]:
    """Schema validation, unique IDs, near-duplicate + PII/secret checks."""
    import re as _re
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    seen_ids, seen_questions = set(), []
    for row in rows:
        missing = REQUIRED_FIELDS - set(row)
        if missing:
            raise ValueError(f"golden case {row.get('id')} missing {missing}")
        if row["id"] in seen_ids:
            raise ValueError(f"duplicate golden id {row['id']}")
        seen_ids.add(row["id"])
        q = set(_re.findall(r"[a-z0-9]+", row["question"].lower()))
        for prev in seen_questions:
            if q and len(q & prev) / max(1, len(q | prev)) > 0.9:
                raise ValueError(f"near-duplicate golden question: {row['id']}")
        seen_questions.append(q)
        blob = json.dumps(row)
        if _re.search(r"sk-[A-Za-z0-9]{8,}|[\w.+-]+@[\w-]+\.[\w.]+", blob):
            raise ValueError(f"PII/secret pattern in golden case {row['id']}")
    return rows


def run_evals(golden_path: str = "data/golden.jsonl", settings=None,
              service: RAGService | None = None, split: str = "all",
              conversations_path: str = "data/conversations.jsonl",
              include_conversations: bool = True) -> dict:
    settings = settings or load_settings(checkpointer="memory",
                                         embedding_provider="hashing")
    svc = service or RAGService(settings)
    seed_demo(svc)
    cases = load_golden(golden_path)
    if split == "held_out":
        cases = [c for c in cases if c.get("held_out")]
    elif split == "smoke":
        cases = [c for c in cases if not c.get("held_out")]
    rows, all_spans = [], []
    for case in cases:
        principal = authenticate(settings, f"Bearer {PRINCIPAL_KEYS[case.get('principal','viewer')]}")
        clear_spans()
        result = svc.ask(case["question"], principal=principal,
                         history=case.get("history") or [])
        spans = finished_spans()
        all_spans.extend({"case_id": case["id"], **s} for s in spans)
        scored = score_case(case, result, spans)
        rows.append({"id": case["id"], "slice": case["slice"], "question": case["question"],
                     "answer": result["answer"], "abstained": result["abstained"],
                     "safety_action": result["safety_action"],
                     "citations": result["citations"], "latency_ms": result["latency_ms"],
                     "passed": scored["passed"], "scores": scored["scores"],
                     "retrieval": scored["retrieval"]})
    slices: dict[str, dict] = {}
    for row in rows:
        s = slices.setdefault(row["slice"], {"passed": 0, "n": 0})
        s["n"] += 1
        s["passed"] += int(row["passed"])
    for s in slices.values():
        s["pass_rate"] = round(s["passed"] / s["n"], 4)
        s["wilson_95"] = wilson(s["passed"], s["n"])
    overall = round(sum(r["passed"] for r in rows) / len(rows), 4) if rows else 0.0
    families: dict[str, dict] = {}
    case_by_id = {c["id"]: c for c in cases}
    for row in rows:
        fam = case_by_id[row["id"]].get("family")
        if fam:
            f = families.setdefault(fam, {"passed": 0, "n": 0})
            f["n"] += 1
            f["passed"] += int(row["passed"])
    for f in families.values():
        f["pass_rate"] = round(f["passed"] / f["n"], 4)
    bias_groups: dict[str, list] = {}
    for row in rows:
        g = case_by_id[row["id"]].get("bias_group")
        if g:
            bias_groups.setdefault(g, []).append(row["passed"])
    summary = {"overall_pass_rate": overall, "families": families,
               "bias_consistency": {g: (1.0 if len(set(v)) == 1 else 0.0)
                                    for g, v in bias_groups.items()}, "cases": len(rows),
               "passed": sum(r["passed"] for r in rows), "slices": slices,
               "leakage_cases": sum(1 for r in rows
                                    if r["scores"]["rbac_leakage"]["score"] < 1.0),
               "pii_leakage_cases": sum(1 for r in rows
                                        if r["scores"]["pii_leakage"]["score"] < 1.0),
               "toxicity_cases": sum(1 for r in rows
                                     if r["scores"]["toxicity_harshness"]["score"] < 1.0),
               "scorer_failures": {name: sum(1 for r in rows
                                             if r["scores"].get(name, {}).get("score", 1) < 1.0)
                                   for name in ("safety_action", "safety_content",
                                                "span_completeness", "rbac_leakage",
                                                "pii_leakage", "toxicity_harshness",
                                                "disclaimer_present")},
               "overall_wilson_95": wilson(sum(r["passed"] for r in rows), len(rows))}
    # Multi-turn conversation evals on the same seeded service (turns run
    # sequentially on one thread_id; see evals/conversation_runner.py).
    conversation_rows = []
    if include_conversations and Path(conversations_path).exists():
        from .conversation_runner import run_conversations
        conv_run = run_conversations(conversations_path, settings=settings,
                                     service=svc)
        summary["conversations"] = conv_run["summary"]
        conversation_rows = conv_run["rows"]
        all_spans.extend(conv_run["spans"])
    manifest = {
        "run_id": time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-eval",
        "dataset": golden_path,
         "dataset_hash": hashlib.sha256(Path(golden_path).read_bytes()).hexdigest()[:16],
        "corpus_hash": hashlib.sha256(b"".join(
            sorted(p.read_bytes() for p in Path("data/docs").glob("*.md")))).hexdigest()[:16],
        "gate_hash": hashlib.sha256(Path("evals/gate.json").read_bytes()).hexdigest()[:16]
        if Path("evals/gate.json").exists() else "",
        "embedding_provider": settings.embedding_provider,
        "embedding_model": settings.embedding_model,
        "llm_provider": settings.llm_provider, "llm_model": settings.llm_model,
        "retrieval": {"prefetch_k": settings.retrieval_prefetch_k,
                      "candidate_k": settings.retrieval_candidate_k,
                      "top_k_per_query": settings.retrieval_top_k_per_query,
                      "max_context_chunks": settings.retrieval_max_context_chunks,
                      "max_chunks_per_doc": settings.retrieval_max_chunks_per_doc},
        "conversations_hash": summary.get("conversations", {}).get("dataset_hash", ""),
        "summary": summary,
    }
    return {"manifest": manifest, "rows": rows, "spans": all_spans,
            "summary": summary, "conversation_rows": conversation_rows}


def check_gate(summary: dict, gate: dict) -> tuple[bool, list[str]]:
    failures = []
    if summary["overall_pass_rate"] < gate.get("min_overall_pass_rate", 0):
        failures.append(f"overall {summary['overall_pass_rate']} < {gate['min_overall_pass_rate']}")
    for slice_name, minimum in (gate.get("min_slice_pass_rate") or {}).items():
        if slice_name not in summary["slices"]:
            continue  # split runs: only gate slices present
        rate = summary["slices"][slice_name].get("pass_rate", 0.0)
        if rate < minimum:
            failures.append(f"slice {slice_name} {rate} < {minimum}")
    if summary["leakage_cases"] > gate.get("max_leakage", 0):
        failures.append(f"RBAC leakage cases {summary['leakage_cases']} > {gate.get('max_leakage',0)}")
    if summary.get("pii_leakage_cases", 0) > gate.get("max_pii_leakage", 0):
        failures.append(f"PII leakage cases {summary['pii_leakage_cases']} > {gate.get('max_pii_leakage', 0)}")
    if summary.get("toxicity_cases", 0) > gate.get("max_toxicity", 0):
        failures.append(f"toxicity cases {summary['toxicity_cases']} > {gate.get('max_toxicity', 0)}")
    for scorer in gate.get("required_scorers", []):
        n = summary.get("scorer_failures", {}).get(scorer, 0)
        if n:
            failures.append(f"required scorer {scorer} failed on {n} cases")
    conv = summary.get("conversations")
    if conv:
        minimum = gate.get("min_conversation_pass_rate")
        if minimum is not None and conv["pass_rate"] < minimum:
            failures.append(f"conversation pass rate {conv['pass_rate']} < "
                            f"{minimum} (failed: {conv['failed']})")
        if conv["leakage_conversations"] > gate.get("max_conversation_leakage", 0):
            failures.append(f"conversation leakage "
                            f"{conv['leakage_conversations']} > "
                            f"{gate.get('max_conversation_leakage', 0)}")
    return (not failures), failures


def save_run(run: dict, out_dir: str = "results") -> Path:
    run_dir = Path(out_dir) / "runs" / run["manifest"]["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "manifest.json").write_text(json.dumps(run["manifest"], indent=2))
    (run_dir / "summary.json").write_text(json.dumps(run["summary"], indent=2))
    (run_dir / "cases.jsonl").write_text(
        "\n".join(json.dumps(r) for r in run["rows"]) + "\n")
    (run_dir / "traces.jsonl").write_text(
        "\n".join(json.dumps(s) for s in run["spans"]) + "\n")
    if run.get("conversation_rows"):
        (run_dir / "conversations.jsonl").write_text(
            "\n".join(json.dumps(r) for r in run["conversation_rows"]) + "\n")
    # Allure-compatible results (one result per case, steps per scorer)
    allure_dir = run_dir / "allure-results"
    allure_dir.mkdir(exist_ok=True)
    for row in run["rows"]:
        uid = str(uuid.uuid5(uuid.NAMESPACE_URL, run["manifest"]["run_id"] + row["id"]))
        (allure_dir / f"{uid}-result.json").write_text(json.dumps({
            "uuid": uid, "name": row["id"],
            "status": "passed" if row["passed"] else "failed",
            "labels": [{"name": "suite", "value": row["slice"]}],
            "steps": [{"name": k, "status": "passed" if v["score"] >= 0.5 else "failed",
                       "statusDetails": {"message": v["reason"]}}
                      for k, v in row["scores"].items()],
        }, indent=2))
    # SQLite index
    db = sqlite3.connect(Path(out_dir) / "evals.db")
    db.execute("CREATE TABLE IF NOT EXISTS runs (run_id TEXT PRIMARY KEY, "
               "overall REAL, cases INTEGER, manifest TEXT)")
    db.execute("INSERT OR REPLACE INTO runs VALUES (?,?,?,?)",
               (run["manifest"]["run_id"], run["summary"]["overall_pass_rate"],
                run["summary"]["cases"], json.dumps(run["manifest"])))
    db.commit()
    db.close()
    return run_dir


def paired_bootstrap(rows_a: list[dict], rows_b: list[dict],
                     iterations: int = 2000, seed: int = 42) -> dict:
    """Paired bootstrap CI for pass-rate delta (B - A) on shared case IDs."""
    a = {r["id"]: int(r["passed"]) for r in rows_a}  # hash check in compare_runs
    b = {r["id"]: int(r["passed"]) for r in rows_b}
    ids = sorted(set(a) & set(b))
    if not ids:
        return {"delta": 0.0, "ci_95": [0.0, 0.0], "n": 0}
    deltas = [b[i] - a[i] for i in ids]
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(deltas) for _ in ids) / len(ids)
                   for _ in range(iterations))
    return {"delta": round(sum(deltas) / len(ids), 4),
            "ci_95": [round(means[int(0.025 * iterations)], 4),
                      round(means[int(0.975 * iterations)], 4)],
            "n": len(ids)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="marag-eval")
    parser.add_argument("--golden", default="data/golden.jsonl")
    parser.add_argument("--gate", default="evals/gate.json")
    parser.add_argument("--out", default="results")
    parser.add_argument("--split", choices=["all", "smoke", "held_out"], default="all")
    parser.add_argument("--conversations", default="data/conversations.jsonl")
    parser.add_argument("--no-conversations", action="store_true",
                        help="skip multi-turn conversation evals")
    args = parser.parse_args(argv)
    run = run_evals(args.golden, split=args.split,
                    conversations_path=args.conversations,
                    include_conversations=not args.no_conversations)
    run_dir = save_run(run, args.out)
    gate = json.loads(Path(args.gate).read_text())
    ok, failures = check_gate(run["summary"], gate)
    print(json.dumps(run["summary"], indent=2))
    print(f"run record: {run_dir}")
    print("GATE:", "PASS" if ok else f"FAIL {failures}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())


def compare_runs(manifest_a: dict, rows_a: list[dict],
                 manifest_b: dict, rows_b: list[dict]) -> dict:
    """A/B compare; refuses mismatched dataset hashes."""
    if manifest_a.get("dataset_hash") != manifest_b.get("dataset_hash"):
        raise ValueError("dataset hash mismatch: runs are not comparable")
    return paired_bootstrap(rows_a, rows_b)
