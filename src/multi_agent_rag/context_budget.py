"""Context-window management: per-model limits, token counting, budget
allocation, lost-in-the-middle-aware packing, deterministic overflow ladder.
Assembled prompt must fit window - output reserve; asserted, never silent."""
from __future__ import annotations

from dataclasses import dataclass, field

from .telemetry import record_metric, span

MODEL_REGISTRY: dict[str, dict] = {
    "extractive-v1": {"context_window": 8192, "max_output_tokens": 1024},
    "gpt-4o-mini": {"context_window": 128_000, "max_output_tokens": 16_384},
    "gpt-4o": {"context_window": 128_000, "max_output_tokens": 16_384},
    "claude-sonnet": {"context_window": 200_000, "max_output_tokens": 8192},
    "llama-3.1-8b": {"context_window": 128_000, "max_output_tokens": 4096},
}
# Per-agent windows: planner/grader/verifier get slices, generator gets full.
AGENT_BUDGETS = {"planner": 4096, "query_understanding": 4096,
                 "retrieval_grader": 4096, "verifier": 8192, "generator": None}


def count_tokens(text: str) -> int:
    """tiktoken if available, else calibrated approximation (~4 chars/token)."""
    try:
        import tiktoken
        return len(tiktoken.get_encoding("cl100k_base").encode(text))
    except Exception:
        return max(1, int(len(text) / 4) + 1)


@dataclass
class PackedContext:
    text: str
    tokens_used: int
    budget: int
    truncated_items: int = 0
    summary_used: bool = False
    included_chunk_ids: list[str] = field(default_factory=list)
    dropped_chunk_ids: list[str] = field(default_factory=list)
    overflow_events: list[str] = field(default_factory=list)


class ContextBudget:
    def __init__(self, model: str = "extractive-v1", agent: str = "generator",
                 safety_margin: int = 256):
        spec = MODEL_REGISTRY.get(model, {"context_window": 8192,
                                          "max_output_tokens": 1024})
        window = AGENT_BUDGETS.get(agent) or spec["context_window"]
        self.budget = window - spec["max_output_tokens"] - safety_margin
        self.agent = agent

    def pack(self, *, system: str, question: str, chunks: list[dict],
             history: list[dict] | None = None, summary: str = "",
             memory_items: list[dict] | None = None,
             tool_results: list[dict] | None = None) -> PackedContext:
        """Allocation order (overflow ladder): system+question are never
        truncated; drop memory -> shrink parents -> drop low chunks ->
        summarize history harder -> (caller abstains if still over)."""
        history = history or []
        memory_items = memory_items or []
        tool_results = tool_results or []
        overflow: list[str] = []
        fixed = count_tokens(system) + count_tokens(question) + 64
        remaining = self.budget - fixed
        assert remaining > 0, "system+question exceed context budget"

        # Conversation: summary + recent turns (sliding window).
        summary_used = bool(summary)
        summary_text = summary
        recent = history[-6:]
        import re as _re
        def _clean(text: str) -> str:
            # Strip prior citation markers: history is context, not evidence,
            # and must never be quoted as a retrieved chunk.
            return _re.sub(r"\[[\w\-]+:[\w\-]+\]", "", str(text))
        summary_text = _clean(summary_text)
        history_text = "\n".join(f"{h.get('role','user')}: {_clean(h.get('text',''))}"
                                 for h in recent)
        while count_tokens(summary_text + history_text) > remaining * 0.25 and recent:
            recent = recent[1:]
            history_text = "\n".join(
                f"{h.get('role','user')}: {_clean(h.get('text',''))}" for h in recent)
            overflow.append("history_window_shrunk")

        # Memory items: token-capped, first to drop.
        memory_text = "\n".join(f"- {m.get('value', {}).get('text', '')}"
                                for m in memory_items[:5])
        if count_tokens(memory_text) > remaining * 0.1:
            memory_text = ""
            overflow.append("memory_items_dropped")

        # Tool results: capped summaries, never raw dumps.
        tool_text_parts = []
        for r in tool_results:
            if r.get("ok"):
                out = str(r.get("output", ""))[:1000]
                tool_text_parts.append(f"Tool {r['tool']} result: {out}")
        tool_text = "\n".join(tool_text_parts)

        used = count_tokens(summary_text + history_text + memory_text + tool_text)
        chunk_budget = remaining - used

        # Rank by score; shrink parent expansion before dropping child chunks.
        ranked = sorted(chunks, key=lambda c: -c.get("score", 0))
        included: list[tuple[dict, str]] = []
        dropped: list[str] = []
        total = 0
        for chunk in ranked:
            from .safety import sanitize_untrusted
            parent = sanitize_untrusted(chunk.get("parent_text") or chunk["text"])
            child = sanitize_untrusted(chunk["text"])
            for candidate, shrunk in ((parent, False), (child, True)):
                cost = count_tokens(candidate) + 16
                if total + cost <= chunk_budget:
                    included.append((chunk, candidate))
                    total += cost
                    if shrunk and parent != child:
                        overflow.append("parent_shrunk_to_child")
                    break
            else:
                dropped.append(chunk["chunk_id"])
                overflow.append("chunk_dropped_low_value")
        # Lost-in-the-middle mitigation: best chunks at start and end.
        reordered: list[tuple[dict, str]] = []
        left: list[tuple[dict, str]] = []
        right: list[tuple[dict, str]] = []
        for i, item in enumerate(included):
            (left if i % 2 == 0 else right).append(item)
        reordered = left + list(reversed(right))
        context_text = "\n".join(
            f"[{c['doc_id']}:{c['chunk_id'][:8]}] {text}" for c, text in reordered)
        parts = [p for p in [summary_text, history_text, memory_text,
                             tool_text, context_text] if p]
        text = "\n\n".join(parts)
        tokens_used = fixed + count_tokens(text)
        assert tokens_used <= self.budget + fixed, "packed prompt exceeds budget"
        if overflow:
            record_metric("context_overflow", 1, {"rag.agent": self.agent})
        with span("context.pack", {"rag.agent": self.agent,
                                   "context.tokens.used": tokens_used,
                                   "context.budget": self.budget,
                                   "context.truncated_items": len(dropped),
                                   "context.summary_used": summary_used}):
            pass
        return PackedContext(
            text=text, tokens_used=tokens_used, budget=self.budget,
            truncated_items=len(dropped), summary_used=summary_used,
            included_chunk_ids=[c["chunk_id"] for c, _ in included],
            dropped_chunk_ids=dropped, overflow_events=overflow)


def summarize_history(history: list[dict], max_tokens: int = 300) -> str:
    """Rolling summary of older turns (extractive offline; LLM in prod).
    Versioned in thread state by the caller."""
    if not history:
        return ""
    facts = []
    for turn in history:
        text = str(turn.get("text", "")).strip()
        if text:
            facts.append(f"{turn.get('role','user')}: {text[:160]}")
    summary = "Earlier conversation: " + " | ".join(facts)
    while count_tokens(summary) > max_tokens and "|" in summary:
        summary = summary.rsplit("|", 1)[0]
    return summary
