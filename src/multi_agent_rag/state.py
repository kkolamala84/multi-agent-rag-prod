"""Shared graph state: typed, reducer-merged, outcomes not raw transcripts.
State schema is versioned; additive fields only for checkpoint compat."""
from __future__ import annotations

import operator
from typing import Annotated, TypedDict

STATE_VERSION = 1


RESET = "__reset__"


def dedupe_chunks(existing: list, new: list) -> list:
    if isinstance(new, dict) and RESET in new:
        return list(new[RESET])
    seen = {c.get("chunk_id") or c.get("idempotency_key") or id(c) for c in existing}
    merged = list(existing)
    for c in new or []:
        key = c.get("chunk_id") or c.get("idempotency_key") or id(c)
        if key not in seen:
            seen.add(key)
            merged.append(c)
    return merged


class AgentState(TypedDict, total=False):
    state_version: int
    # identity (from authenticated caller, never from LLM output)
    tenant_id: str
    user_id: str
    acl_groups: list[str]
    scopes: list[str]
    roles: list[str]
    clearance: str
    metadata_filters: dict
    thread_id: str
    # conversation
    question: str                 # original user query, preserved verbatim
    history: list[dict]           # prior turns {role, text} (bounded)
    conversation_summary: str
    summary_version: int
    context_tokens_used: int
    context_budget: int
    memory_context: list[dict]    # long-term memory read at planning time
    # query understanding
    intent: str                   # factual|comparison|multi_hop|tool|memory|unsafe|chitchat
    standalone_question: str      # rewritten, self-contained
    sub_queries: list[str]
    expanded_queries: list[str]   # multi-query expansion
    step_back_query: str
    entities: dict                # extracted dates/doc types/etc.
    query_rewrite_notes: list[str]
    # planning
    plan: dict
    tool_requests: list[dict]     # [{tool, args, reason}]
    # retrieval
    retrieved: Annotated[list[dict], dedupe_chunks]  # {"__reset__": [...]} replaces
    retrieval_attempts: int
    grade: dict                   # {verdict, best_score, relevant_count}
    # tools
    tool_results: Annotated[list[dict], dedupe_chunks]
    tool_calls_made: int
    approved_tools: list[str]
    # generation / verification
    draft: str
    answer: str
    citations: list[str]
    verification: dict
    verify_attempts: int
    # outcome
    safety_action: str            # none|safe_completion|emergency|blocked_injection
    abstained: bool
    status: str                   # running|answered|abstained|blocked|error
    # budgets / accounting
    input_tokens: int
    output_tokens: int
    cost_usd: float
    steps: int
    errors: Annotated[list[str], operator.add]
    trace_id: str
    model_used: str
    memory_written: int
