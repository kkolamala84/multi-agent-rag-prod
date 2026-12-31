# Architecture

![Architecture](architecture.png)

```mermaid
flowchart LR
  C[Clients / MCP clients] --> LB[Ingress / LB]
  LB --> API[FastAPI replicas x3+<br/>RBAC auth, rate limit, SSE]
  API --> G[LangGraph agents]
  G --> Q[(Qdrant hybrid)]
  G --> PG[(Postgres checkpoints + memory)]
  G --> TG[ToolGateway] --> MCP[External MCP servers]
  G --> LLM[LLM failover chain]
  API --> OTEL[OTel Collector] --> OBS[Tempo/Loki/Prometheus/Langfuse]
  EV[Eval harness] --> G
```

## LangChain vs LangGraph split

| Concern | Owner |
|---|---|
| Chat model abstraction (`BaseChatModel`, extractive offline default, OpenAI-compatible optional) | LangChain |
| Embeddings interface, `Document`, `BaseRetriever` over Qdrant hybrid | LangChain |
| Tools (`@tool`/`StructuredTool`), prompt templates (versioned), output parsers, callbacks (token/cost → OTel) | LangChain |
| Text splitters for ingestion | LangChain |
| State, routing, cycles, `Send` fan-out, conditional edges | LangGraph |
| Checkpointing, resume/replay, interrupts (HITL), long-term Store | LangGraph |
| Domain logic (safety, grading, verification, RBAC policy) | Plain Python services |

Pinned compatible versions are in `pyproject.toml` (langgraph 1.3.x,
langchain 1.7.x, langchain-core 1.9.x, mcp 2.x — note mcp v2 renamed
FastMCP → MCPServer; a compat import handles both).

## Agent roster

`safety_guard → query_understanding → planner → retriever fan-out (Send per
sub-query) → retrieval_grader → (rewrite ≤2 → planner) → tool_agent →
generator → verifier → (repair ≤1 → verifier) → memory_writer → responder`

Loop bounds: recursion_limit=50, rewrite ≤2, verify ≤1, tool calls ≤8,
sub-queries ≤5, per-run token/cost/time budgets. Bound hit → abstain with
citations, never silent truncation.

## Query understanding (terminology)

**Query understanding / rewriting / transformation** = inference-time stage
where the user prompt is reviewed and rewritten/expanded for retrieval. It is
**not fine-tuning** (no weights change). Steps: intent classification,
entity/metadata extraction (dates, doc types), normalization,
standalone-question rewriting from conversation memory (pronoun/follow-up
resolution), decomposition into sub-queries, multi-query expansion, step-back
query, HyDE behind a config flag default OFF (eval-gated). Original query is
preserved in state/traces; rewrites recorded hashed/redacted with
`prompt_version`. Guardrails: no intent drift, no invented filters, injection
in user text treated as data.

## Request lifecycle (sequence)

```mermaid
sequenceDiagram
  participant U as Client
  participant API as FastAPI (RBAC)
  participant G as LangGraph
  participant Q as Qdrant
  participant PG as Postgres (checkpoint/store)
  participant T as ToolGateway/MCP
  participant L as LLM chain
  U->>API: POST /v1/chat (Bearer key/JWT)
  API->>API: authenticate → Principal (auth only)
  API->>G: invoke(state, thread_id) [span invoke_agent]
  G->>PG: checkpoint super-step
  G->>G: safety_guard [span] → query_understanding [span]
  G->>Q: hybrid search per sub-query (RBAC filter) [spans retrieval/embeddings]
  G->>G: grader (rewrite loop ≤2)
  G->>T: tool calls if planned [span execute_tool]
  G->>L: grounded generation [span chat]
  G->>G: verifier (repair ≤1) → memory_writer
  G->>PG: checkpoint + memory write
  G-->>API: answer + citations + trace_id
  API-->>U: JSON / SSE
```

## Graph routing (state diagram)

```mermaid
stateDiagram-v2
  [*] --> safety_guard
  safety_guard --> query_understanding: safe
  safety_guard --> memory_writer: blocked/emergency
  query_understanding --> planner
  planner --> retriever: Send fan-out
  retriever --> retrieval_grader
  retrieval_grader --> planner: insufficient, rewrites left
  retrieval_grader --> tool_agent: sufficient / bound hit
  tool_agent --> generator
  generator --> verifier
  verifier --> generator: repair (≤1, via repair node)
  verifier --> memory_writer: ok / bound hit
  memory_writer --> responder
  responder --> [*]
```

## Context-window management

`ContextBudget` manager: per-model registry (context window, max output),
token counting (tiktoken or calibrated approximation), allocation across
system/summary/recent turns/chunks/tool results/memory with reserved output +
safety margin, hard cap asserted. Packing ranks by rerank score, best chunks
at start/end (lost-in-the-middle mitigation), per-doc cap, parent expansion
shrunk before child chunks dropped, citations never truncated. Conversation:
sliding window + rolling summary versioned in state. Overflow ladder: drop
memory → shrink parents → drop low chunks → shrink history → abstain.
Per-agent budgets recorded as span attributes (`context.tokens.used`,
`context.budget`, `context.truncated_items`, `context.summary_used`).
