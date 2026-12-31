from multi_agent_rag.context_budget import ContextBudget, count_tokens, summarize_history


def _chunks(n=20):
    return [{"chunk_id": f"c{i}", "doc_id": f"doc{i % 3}", "score": 1.0 - i * 0.01,
             "text": "word " * 200, "parent_text": "parent " * 600}
            for i in range(n)]


def test_packing_under_tiny_window():
    budget = ContextBudget(model="extractive-v1", agent="generator")
    budget.budget = 1200  # tiny window
    packed = budget.pack(system="sys", question="q?", chunks=_chunks())
    assert packed.tokens_used <= budget.budget + count_tokens("sys") + 100
    assert packed.truncated_items > 0
    assert packed.included_chunk_ids  # highest-value kept
    assert packed.included_chunk_ids[0] == "c0"


def test_lost_in_middle_ordering():
    budget = ContextBudget(model="gpt-4o-mini", agent="generator")
    packed = budget.pack(system="sys", question="q?", chunks=_chunks(6))
    lines = [ln for ln in packed.text.splitlines() if ln.startswith("[")]
    assert lines[0].startswith("[doc0:c0]")  # best first


def test_long_conversation_summary_retains_facts():
    history = [{"role": "user", "text": f"My project codename is Falcon-{i} and "
                                        f"the deadline is March {i+1}"}
               for i in range(10)]
    summary = summarize_history(history, max_tokens=200)
    assert "Falcon-0" in summary
    assert count_tokens(summary) <= 220


def test_per_agent_budgets():
    assert ContextBudget(agent="planner").budget < ContextBudget(agent="generator").budget
