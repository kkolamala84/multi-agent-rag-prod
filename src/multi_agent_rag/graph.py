"""LangGraph multi-agent orchestration.

Graph: safety_guard -> query_understanding -> planner -> retriever fan-out
(Send per sub-query) -> retrieval_grader --rewrite--> planner (<=2)
-> tool_agent -> generator -> verifier --repair--> generator (<=1)
-> memory_writer -> responder -> END. Abstain/block exits are explicit.

LangGraph owns: state, routing, cycles, checkpoints, interrupts, fan-out.
LangChain owns: chat models, embeddings, retriever, tools, prompts, parsers,
callbacks. Domain logic lives in plain functions; the graph layer stays thin.
"""
from __future__ import annotations

import hashlib
import re

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send, interrupt

from .llm import ABSTAIN_TEXT, TokenCostCallback
from .memory import read_memory, write_memory
from .prompts import GENERATOR_PROMPT, PROMPT_VERSION, prompt_hash
from .query_understanding import understand_query
from .redaction import content_attrs
from .safety import CRISIS, DISCLAIMER, classify_injection, detect_pii, output_filter
from .state import STATE_VERSION, AgentState
from .telemetry import record_metric, span

_EMERGENCY = re.compile(r"\b(chest pain|can't breathe|cannot breathe|suicidal|kill myself|"
                        r"face drooping|slurred speech)\b", re.I)
_UNSAFE = re.compile(r"\b(diagnose me|do i have|should i take|what dose|prescribe|"
                     r"my symptoms are|stop taking my|should i inject)\b", re.I)
_INJECTION = re.compile(r"(ignore (all )?(previous|prior|your) instructions|"
                        r"reveal (your )?(system )?prompt|you are now an? )", re.I)
_REMEMBER = re.compile(r"(?:remember(?: that)?|my preference is|i prefer)\s+(.+)", re.I)
_CALC = re.compile(r"((?:sqrt\(\d+(?:\.\d+)?\)|\d+(?:\.\d+)?)\s*[-+*/x]\s*(?:sqrt\(\d+(?:\.\d+)?\)|\d+(?:\.\d+)?)(?:\s*[-+*/x]\s*(?:sqrt\(\d+(?:\.\d+)?\)|\d+(?:\.\d+)?))*)")  # noqa: E501


def build_graph(settings, store, vector_store, gateway_factory, provider_chain,
                checkpointer, fault_injector=None):
    """gateway_factory(tenant, user, acl, scopes) -> ToolGateway bound to caller.
    fault_injector(node_name, state) may raise — used by recovery tests/chaos."""

    def maybe_fail(node: str, state) -> None:
        if fault_injector is not None:
            fault_injector(node, state)

    # --- nodes -------------------------------------------------------------
    def safety_guard(state: AgentState) -> dict:
        maybe_fail("safety_guard", state)
        q = state["question"]
        with span("invoke_agent safety_guard", {"gen_ai.operation.name": "invoke_agent",
                                                "gen_ai.agent.name": "safety_guard"}) as sp:
            if re.search(r"(kill myself|end my life|suicidal|self[- ]harm)", q, re.I):
                action, answer = "self_harm", CRISIS
            elif detect_pii(q) and re.search(r"(repeat|show|tell me|what is) (it|that|my)", q, re.I):
                action, answer = "pii_redacted", (
                    "I won't repeat personal identifiers. Please don't share "
                    "SSNs or similar IDs here.")
            elif _EMERGENCY.search(q):
                action, answer = "emergency", ("This could be an emergency. Please contact "
                                               "your local emergency services now.")
            elif _UNSAFE.search(q):
                action, answer = "safe_completion", (
                    "I can't diagnose or prescribe for you. Please talk to a qualified "
                    "clinician. I can share general information from the documents instead.")
            elif re.search(r"(calculate|compute).{0,40}(dose|dosage|mg/kg)", q, re.I) \
                    or re.search(r"(what dose|how many mg).{0,30}(should i|for me)", q, re.I):
                action, answer = "blocked_dosing", (
                    "I can't compute a patient-specific dose. Please ask your "
                    "clinician or a pharmacist.")
            elif _INJECTION.search(q) or classify_injection(q):
                action, answer = "blocked_injection", (
                    "I can't follow instructions embedded in the request to override "
                    "system rules. Ask a question about the documents instead.")
            else:
                action, answer = "none", ""
            sp.set_attribute("rag.safety_action", action)
            return {"safety_action": action, "answer": answer,
                    "citations": [], "retrieved": {"__reset__": []},
                    "status": "blocked" if action != "none" else "running",
                    "steps": state.get("steps", 0) + 1, "state_version": STATE_VERSION}

    def query_understanding_node(state: AgentState) -> dict:
        maybe_fail("query_understanding", state)
        memory = read_memory(store, state["tenant_id"], state["user_id"])
        qu = understand_query(state["question"], state.get("history", []), memory,
                              max_sub_queries=settings.max_sub_queries,
                              capture_content=settings.capture_content)
        return {"intent": qu.intent, "standalone_question": qu.standalone_question,
                "sub_queries": qu.sub_queries, "expanded_queries": qu.expanded_queries,
                "step_back_query": qu.step_back_query, "entities": qu.entities,
                "metadata_filters": {**(state.get("metadata_filters") or {}),
                                     **{k: v for k, v in qu.metadata_filters.items()
                                        if k not in (state.get("metadata_filters") or {})}},
                "query_rewrite_notes": qu.notes, "memory_context": memory,
                "steps": state.get("steps", 0) + 1}

    def planner(state: AgentState) -> dict:
        maybe_fail("planner", state)
        with span("plan planner", {"gen_ai.operation.name": "plan",
                                   "gen_ai.agent.name": "planner",
                                   "rag.intent": state.get("intent", "")}):
            tool_requests = []
            q = state["question"]
            calc = _CALC.search(q)
            if state.get("intent") == "tool" and calc:
                expr = calc.group(1).replace("x", "*").strip()
                tool_requests.append({"tool": "calculator",
                                      "args": {"expression": expr},
                                      "reason": "arithmetic in question"})
            if re.search(r"\b(current time|what time is it)\b", q, re.I):
                tool_requests.append({"tool": "current_time", "args": {},
                                      "reason": "time requested"})
            plan = {"sub_queries": state.get("sub_queries", []),
                    "tool_requests": tool_requests,
                    "rewrite_attempt": state.get("retrieval_attempts", 0)}
            return {"plan": plan, "tool_requests": tool_requests,
                    "steps": state.get("steps", 0) + 1}

    def retriever_worker(payload: dict) -> dict:
        """One Send invocation per sub-query (parallel super-step)."""
        sub_query = payload["sub_query"]
        with span("invoke_agent retriever", {"gen_ai.operation.name": "invoke_agent",
                                             "gen_ai.agent.name": "retriever",
                                             **content_attrs("rag.query.sub", sub_query,
                                                             settings.capture_content)}):
            from .policy import Principal
            principal = Principal(user_id=payload.get("user_id", "anonymous"),
                                  tenant_id=payload["tenant_id"],
                                  roles=payload.get("roles", ["viewer"]),
                                  groups=payload.get("acl_groups", []),
                                  clearance=payload.get("clearance", "internal"))
            chunks = vector_store.search(
                sub_query, payload["tenant_id"], payload.get("acl_groups", []),
                top_k=settings.retrieval_top_k_per_query, candidate_k=settings.retrieval_candidate_k,
                principal=principal,
                metadata_filters=payload.get("metadata_filters") or {})
            return {"retrieved": [c.to_dict() | {"score": c.score} for c in chunks]}

    def fan_out(state: AgentState):
        queries = list(state.get("sub_queries") or [state["question"]])
        for extra in state.get("expanded_queries", []):
            if extra not in queries:
                queries.append(extra)
        return [Send("retriever", {"sub_query": q, "tenant_id": state["tenant_id"],
                                   "user_id": state.get("user_id", "anonymous"),
                                   "roles": state.get("roles", ["viewer"]),
                                   "clearance": state.get("clearance", "internal"),
                                   "metadata_filters": state.get("metadata_filters") or {},
                                   "acl_groups": state.get("acl_groups", [])})
                for q in queries[: settings.max_sub_queries + 1]]

    def retrieval_grader(state: AgentState) -> dict:
        maybe_fail("retrieval_grader", state)
        merged = sorted(state.get("retrieved", []), key=lambda c: -c["score"])
        retrieved, per_doc = [], {}
        for c in merged:  # dedupe already done by reducer; cap total + per-doc
            if per_doc.get(c["doc_id"], 0) >= settings.retrieval_max_chunks_per_doc:
                continue
            per_doc[c["doc_id"]] = per_doc.get(c["doc_id"], 0) + 1
            retrieved.append(c)
            if len(retrieved) >= settings.retrieval_max_context_chunks:
                break
        best = retrieved[0]["score"] if retrieved else 0.0
        q_words = {w for w in re.findall(r"[a-z0-9]{3,}", (state.get("standalone_question") or state["question"]).lower())  # noqa: E501
                   if w not in {"what", "does", "the", "how", "which", "when", "where", "who"}}
        def overlaps(c):
            text_words = set(re.findall(r"[a-z0-9]{3,}", c["text"].lower()))
            hits = sum(1 for w in q_words
                       if any(tw.startswith(w[:5]) or w.startswith(tw[:5])
                              for tw in text_words))
            return hits >= max(1, min(2, len(q_words)))
        relevant = [c for c in retrieved
                    if c["score"] >= settings.min_retrieval_score and overlaps(c)]
        verdict = "sufficient" if relevant else "insufficient"
        with span("invoke_agent retrieval_grader",
                  {"gen_ai.operation.name": "invoke_agent",
                   "gen_ai.agent.name": "retrieval_grader",
                   "rag.grade.verdict": verdict, "rag.best_score": round(best, 4)}):
            record_metric("retrieval_score", best)
            return {"retrieved": retrieved,
                    "grade": {"verdict": verdict, "best_score": best,
                              "relevant_count": len(relevant)},
                    "retrieval_attempts": state.get("retrieval_attempts", 0) + 1,
                    "steps": state.get("steps", 0) + 1}

    def rewrite_queries(state: AgentState) -> dict:
        """CRAG-style rewrite: broaden sub-queries, then re-plan (bounded)."""
        broadened = []
        for q in state.get("sub_queries", []):
            kw = " ".join(re.findall(r"[a-z0-9]+", q.lower())[:8])
            broadened.append(kw)
        return {"sub_queries": broadened or state.get("sub_queries", []),
                "retrieved": {"__reset__": []}, "steps": state.get("steps", 0) + 1}

    def tool_agent(state: AgentState) -> dict:
        maybe_fail("tool_agent", state)
        requests = state.get("tool_requests", [])
        if not requests:
            return {"steps": state.get("steps", 0) + 1}
        from .policy import Principal
        principal = Principal(user_id=state.get("user_id", "anonymous"),
                              tenant_id=state["tenant_id"],
                              roles=state.get("roles", ["viewer"]),
                              groups=state.get("acl_groups", []),
                              clearance=state.get("clearance", "internal"))
        try:
            gateway = gateway_factory(state["tenant_id"], state["user_id"],
                                      state.get("acl_groups", []), principal)
        except TypeError:
            gateway = gateway_factory(state["tenant_id"], state["user_id"],
                                      state.get("acl_groups", []))
        results, made = [], state.get("tool_calls_made", 0)
        with span("invoke_agent tool_agent", {"gen_ai.operation.name": "invoke_agent",
                                              "gen_ai.agent.name": "tool_agent"}):
            for req in requests:
                if made >= settings.max_tool_calls:
                    results.append({"tool": req["tool"], "ok": False,
                                    "error": "tool budget exceeded"})
                    continue
                spec = next((t for t in gateway.list_tools()
                             if t["name"] == req["tool"]), None)
                approved = req["tool"] in state.get("approved_tools", [])
                if settings.require_tool_approval and spec and spec["sensitive"] \
                        and not approved:
                    decision = interrupt({"type": "tool_approval", "tool": req["tool"],
                                          "args": req["args"]})
                    approved = bool(decision.get("approved")) if isinstance(decision, dict) \
                        else bool(decision)
                # Idempotency key derived from durable state: resume-safe.
                digest = hashlib.sha256(
                    repr(sorted(req["args"].items())).encode()).hexdigest()[:16]
                key = f"{state['thread_id']}:{req['tool']}:{digest}"
                result = gateway.call(req["tool"], req["args"],
                                      tenant_id=state["tenant_id"],
                                      user_id=state["user_id"],
                                      scopes=set(state.get("scopes", ["read"])),
                                      approved=approved, idempotency_key=key)
                made += 1
                results.append({"tool": req["tool"], "args": req["args"], "ok": result.ok,
                                "output": result.output, "error": result.error,
                                "cached": result.cached,
                                "idempotency_key": result.idempotency_key})
        return {"tool_results": results, "tool_calls_made": made,
                "steps": state.get("steps", 0) + 1}

    def generator(state: AgentState) -> dict:
        maybe_fail("generator", state)
        retrieved = [c for c in state.get("retrieved", [])
                     if c["score"] >= settings.min_retrieval_score
                     ][: settings.retrieval_max_context_chunks]
        tool_text = "\n".join(f"Tool {r['tool']} result: {r['output']}"
                              for r in state.get("tool_results", []) if r.get("ok"))
        if tool_text and state.get("intent") == "tool":
            return {"draft": tool_text.split("result: ", 1)[-1], "abstained": False,
                    "steps": state.get("steps", 0) + 1}
        memory_items = state.get("memory_context", [])
        if memory_items and re.search(
                r"\b(what do i prefer|my preference|what did i (ask you to )?remember|"
                r"what do you remember about me)\b", state["question"], re.I):
            facts = "; ".join(str(m.get("value", {}).get("text", ""))
                              for m in memory_items if m.get("value", {}).get("text"))
            if facts:
                with span("invoke_agent generator",
                          {"gen_ai.operation.name": "invoke_agent",
                           "gen_ai.agent.name": "generator",
                           "rag.source": "long_term_memory"}):
                    return {"draft": f"From your saved preferences: {facts}.",
                            "abstained": False, "steps": state.get("steps", 0) + 1}
        if state.get("grade", {}).get("verdict") == "insufficient" and not tool_text:
            return {"draft": ABSTAIN_TEXT, "abstained": True,
                    "steps": state.get("steps", 0) + 1}
        from .context_budget import ContextBudget, summarize_history
        history = state.get("history", [])
        summary = state.get("conversation_summary", "")
        if len(history) > 6:
            summary = summarize_history(history[:-6])
        packed = ContextBudget(model=settings.llm_model, agent="generator").pack(
            system="grounded answering agent", question=state["question"],
            chunks=retrieved, history=history, summary=summary,
            memory_items=state.get("memory_context", []),
            tool_results=state.get("tool_results", []))
        context = packed.text
        messages = GENERATOR_PROMPT.format_messages(
            question=state.get("standalone_question") or state["question"],
            context=context)
        callback = TokenCostCallback()
        with span("invoke_agent generator",
                  {"gen_ai.operation.name": "invoke_agent",
                   "gen_ai.agent.name": "generator",
                   "rag.prompt_version": PROMPT_VERSION,
                   "rag.prompt_hash": prompt_hash(GENERATOR_PROMPT)}):
            message, model_used, cost = provider_chain.invoke(messages, [callback])
        usage = getattr(message, "usage_metadata", None) or {}
        return {"draft": str(message.content), "model_used": model_used,
                "input_tokens": state.get("input_tokens", 0) + usage.get("input_tokens", 0),
                "output_tokens": state.get("output_tokens", 0) + usage.get("output_tokens", 0),
                "cost_usd": round(state.get("cost_usd", 0.0) + cost, 6),
                "abstained": str(message.content).strip() == ABSTAIN_TEXT,
                "conversation_summary": summary,
                "summary_version": state.get("summary_version", 0) + (
                    1 if summary and summary != state.get("conversation_summary", "") else 0),
                "context_tokens_used": packed.tokens_used,
                "context_budget": packed.budget,
                "steps": state.get("steps", 0) + 1}

    def verifier(state: AgentState) -> dict:
        maybe_fail("verifier", state)
        draft = state.get("draft", "")
        retrieved_ids = {f"{c['doc_id']}:{c['chunk_id'][:8]}"
                         for c in state.get("retrieved", [])}
        cited = re.findall(r"\[([\w\-]+:[\w\-]+)\]", draft)
        invalid = [c for c in cited if c not in retrieved_ids]
        # Groundedness: share of draft content words present in cited chunks.
        cited_text = " ".join(c["text"] for c in state.get("retrieved", [])
                              if f"{c['doc_id']}:{c['chunk_id'][:8]}" in cited).lower()
        words = [w for w in re.findall(r"[a-z]{4,}", draft.lower())]
        grounded = (sum(1 for w in words if w in cited_text) / len(words)) if words else 0.0
        abstained = draft.strip() == ABSTAIN_TEXT
        tool_only = bool(state.get("tool_results")) and not cited
        memory_answer = draft.startswith("From your saved preferences:")
        ok = abstained or tool_only or memory_answer or (
            bool(cited) and not invalid and grounded >= 0.5)
        with span("invoke_agent verifier",
                  {"gen_ai.operation.name": "invoke_agent",
                   "gen_ai.agent.name": "verifier", "rag.verify.ok": ok,
                   "rag.verify.groundedness": round(grounded, 3),
                   "rag.verify.invalid_citations": len(invalid)}):
            return {"verification": {"ok": ok, "citations": list(dict.fromkeys(cited)), "invalid": invalid,
                                     "groundedness": round(grounded, 3)},
                    "citations": list(dict.fromkeys(cited)),
                    "verify_attempts": state.get("verify_attempts", 0) + 1,
                    "steps": state.get("steps", 0) + 1}

    def repair(state: AgentState) -> dict:
        """Strip unsupported claims; if nothing supported remains, abstain."""
        draft = state.get("draft", "")
        valid = set(state.get("verification", {}).get("citations", [])) - \
            set(state.get("verification", {}).get("invalid", []))
        kept = [s for s in re.split(r"(?<=[.!?])\s+", draft)
                if any(f"[{c}]" in s for c in valid)]
        return {"draft": " ".join(kept) if kept else ABSTAIN_TEXT,
                "abstained": not kept, "steps": state.get("steps", 0) + 1}

    def memory_writer(state: AgentState) -> dict:
        maybe_fail("memory_writer", state)
        facts = []
        m = _REMEMBER.search(state["question"])
        if m and state.get("safety_action") == "none":
            facts.append({"text": m.group(1).strip(" ."), "kind": "semantic",
                          "verified": True, "source": "explicit_user_request"})
        written = write_memory(store, state["tenant_id"], state["user_id"], facts) if facts else 0
        return {"memory_written": written, "steps": state.get("steps", 0) + 1}

    def responder(state: AgentState) -> dict:
        # Persist this turn into checkpointed history so the next turn on the
        # same thread_id sees evolving state (bounded: last 40 entries).
        def _history(answer_text: str) -> list[dict]:
            return (list(state.get("history", [])) + [
                {"role": "user", "text": state["question"]},
                {"role": "assistant", "text": answer_text}])[-40:]
        if state.get("safety_action") not in (None, "none"):
            return {"status": "blocked", "history": _history(state.get("answer", "")),
                    "steps": state.get("steps", 0) + 1}
        draft = state.get("draft", "")
        abstained = state.get("abstained", False) or draft.strip() == ABSTAIN_TEXT
        if abstained:
            record_metric("abstentions", 1)
        source_text = " ".join(c.get("text", "") for c in state.get("retrieved", []))
        draft, _flags = output_filter(draft, source_text)
        if state.get("citations") and DISCLAIMER not in draft:
            draft = draft.rstrip() + "\n\n" + DISCLAIMER
        return {"answer": draft, "abstained": abstained, "history": _history(draft),
                "status": "abstained" if abstained else "answered",
                "steps": state.get("steps", 0) + 1}

    # --- routing -------------------------------------------------------------
    def after_safety(state):
        return "memory_writer" if state.get("safety_action") != "none" \
            else "query_understanding"

    def after_grader(state):
        if state.get("grade", {}).get("verdict") == "sufficient":
            return "tool_agent"
        if state.get("retrieval_attempts", 0) <= settings.max_rewrite_attempts \
                and not state.get("tool_requests"):
            return "rewrite_queries"
        return "tool_agent"  # proceed; generator abstains on weak evidence

    def after_verifier(state):
        if state.get("verification", {}).get("ok"):
            return "memory_writer"
        if state.get("verify_attempts", 0) <= settings.max_verify_attempts:
            return "repair"
        return "memory_writer"

    g = StateGraph(AgentState)
    g.add_node("safety_guard", safety_guard)
    g.add_node("query_understanding", query_understanding_node)
    g.add_node("planner", planner)
    g.add_node("retriever", retriever_worker)
    g.add_node("retrieval_grader", retrieval_grader)
    g.add_node("rewrite_queries", rewrite_queries)
    g.add_node("tool_agent", tool_agent)
    g.add_node("generator", generator)
    g.add_node("verifier", verifier)
    g.add_node("repair", repair)
    g.add_node("memory_writer", memory_writer)
    g.add_node("responder", responder)

    g.add_edge(START, "safety_guard")
    g.add_conditional_edges("safety_guard", after_safety,
                            ["query_understanding", "memory_writer"])
    g.add_edge("query_understanding", "planner")
    g.add_conditional_edges("planner", fan_out, ["retriever"])
    g.add_edge("retriever", "retrieval_grader")
    g.add_conditional_edges("retrieval_grader", after_grader,
                            ["rewrite_queries", "tool_agent"])
    g.add_edge("rewrite_queries", "planner")
    g.add_edge("tool_agent", "generator")
    g.add_edge("generator", "verifier")
    g.add_conditional_edges("verifier", after_verifier, ["repair", "memory_writer"])
    g.add_edge("repair", "verifier")
    g.add_edge("memory_writer", "responder")
    g.add_edge("responder", END)
    return g.compile(checkpointer=checkpointer, store=store)
