"""LangChain chat-model abstraction.

Default: ExtractiveChatModel — a real BaseChatModel that answers extractively
from retrieved context, fully offline (no API key). Optional: any
OpenAI-compatible endpoint. Provider failover chain with circuit breaker:
primary -> secondary -> extractive fallback -> abstain (see docs/HA.md).
"""
from __future__ import annotations

import re
import time
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import ConfigDict

from .resilience import BULKHEADS, CircuitBreaker
from .telemetry import GEN_AI_INPUT_TOKENS, GEN_AI_OUTPUT_TOKENS, record_metric, span

ABSTAIN_TEXT = "I don't have enough information in the provided documents to answer that."
_COST_PER_1K = {"gpt-4o-mini": 0.00015, "gpt-4o": 0.0025}


def approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class TokenCostCallback(BaseCallbackHandler):
    """LangChain callback feeding token/cost tracking into OpenTelemetry."""

    def __init__(self):
        self.input_tokens = 0
        self.output_tokens = 0
        self.cost_usd = 0.0

    def on_llm_end(self, response, **kwargs: Any) -> None:
        usage = {}
        try:
            usage = response.generations[0][0].message.usage_metadata or {}
        except Exception:
            pass
        self.input_tokens += usage.get("input_tokens", 0)
        self.output_tokens += usage.get("output_tokens", 0)
        record_metric("tokens", usage.get("input_tokens", 0), {"direction": "input"})
        record_metric("tokens", usage.get("output_tokens", 0), {"direction": "output"})


class ExtractiveChatModel(BaseChatModel):
    """Offline grounded generator: selects the most relevant sentences from the
    context embedded in the prompt and cites their chunks. Deterministic."""
    model_config = ConfigDict(arbitrary_types_allowed=True)
    model_name: str = "extractive-v1"
    max_sentences: int = 4

    @property
    def _llm_type(self) -> str:
        return "extractive"

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None,
                  **kwargs: Any) -> ChatResult:
        prompt = "\n".join(str(m.content) for m in messages)
        # Context chunks are embedded as: [doc:chunk] text  (one per block)
        context_part = prompt.split("Context:", 1)[-1].split("Answer with citations:")[0]
        blocks = re.findall(r"\[([\w\-]+:[\w\-]+)\]\s*(.*?)(?=\n\[[\w\-]+:[\w\-]+\]|\Z)",
                            context_part, re.S)
        question = ""
        m = re.search(r"Question:\s*(.+)", prompt)
        if m:
            question = m.group(1)
        q_tokens = set(re.findall(r"[a-z0-9]+", question.lower())) - {
            "what", "does", "the", "is", "are", "how", "why", "when", "which", "and", "for"}
        # IDF-weighted sentence selection: rare question terms matter most.
        import math
        sentences = []
        for cite, body in blocks:
            for sentence in re.split(r"(?<=[.!?])\s+", body.replace("\n", " ")):
                s = re.sub(r"^\[[\w\-]+:[\w\-]+\]\s*", "", sentence.strip())
                if " — " in s and len(s.split(" — ")[0].split()) <= 4:
                    s = s.split(" — ", 1)[1]
                s = re.sub(r"^[A-Z][A-Za-z ]{2,30}?(?=[A-Z][a-z]+ )", "", s).strip()
                if len(s) >= 25 and not s.startswith("#") and not re.match(
                        r"(user|assistant):", s):
                    sentences.append((s, cite))
        df = {tok: sum(1 for s, _ in sentences if tok in s.lower()) for tok in q_tokens}
        scored: list[tuple[float, str, str]] = []
        for s, cite in sentences:
            low = s.lower()
            score = sum(math.log(1 + len(sentences) / (1 + df[tok]))
                        for tok in q_tokens if tok in low)
            # Numbers in the question must match numbers in the sentence.
            q_nums = set(re.findall(r"\d+(?:\.\d+)?", question))
            if q_nums and q_nums & set(re.findall(r"\d+(?:\.\d+)?", s)):
                score += 2.0
            if score > 0:
                scored.append((score, s, cite))
        scored.sort(key=lambda x: -x[0])
        chosen, seen = [], set()
        for _, s, cite in scored:
            if s in seen:
                continue
            seen.add(s)
            chosen.append(f"{s} [{cite}]")
            if len(chosen) >= self.max_sentences:
                break
        text = " ".join(chosen) if chosen else ABSTAIN_TEXT
        usage = {"input_tokens": approx_tokens(prompt), "output_tokens": approx_tokens(text),
                 "total_tokens": approx_tokens(prompt) + approx_tokens(text)}
        msg = AIMessage(content=text, usage_metadata=usage,
                        response_metadata={"model_name": self.model_name,
                                           "finish_reason": "stop"})
        return ChatResult(generations=[ChatGeneration(message=msg)])


class ProviderChain:
    """Failover: primary chat model -> secondary -> extractive fallback.
    Each hop circuit-broken; degradation is explicit in the trace."""

    def __init__(self, settings):
        self.settings = settings
        self.breakers: dict[str, CircuitBreaker] = {}
        self.models: list[tuple[str, BaseChatModel]] = []
        if settings.llm_provider == "openai-compatible" and settings.llm_api_key:
            from langchain_openai import ChatOpenAI  # optional prod extra
            self.models.append((settings.llm_model, ChatOpenAI(
                model=settings.llm_model, base_url=settings.llm_base_url,
                api_key=settings.llm_api_key, temperature=settings.temperature,
                timeout=30, max_retries=0)))
            if settings.llm_fallback_model:
                self.models.append((settings.llm_fallback_model, ChatOpenAI(
                    model=settings.llm_fallback_model, base_url=settings.llm_base_url,
                    api_key=settings.llm_api_key, temperature=settings.temperature,
                    timeout=30, max_retries=0)))
        self.models.append(("extractive-v1", ExtractiveChatModel()))
        for name, _ in self.models:
            self.breakers[name] = CircuitBreaker(f"llm:{name}", failure_threshold=3,
                                                 reset_seconds=30)

    def invoke(self, messages, callbacks=None) -> tuple[AIMessage, str, float]:
        """Returns (message, model_used, cost_usd)."""
        last_exc: Exception | None = None
        for name, model in self.models:
            started = time.perf_counter()
            try:
                with BULKHEADS["llm"], span(f"chat {name}", {
                        "gen_ai.operation.name": "chat",
                        "gen_ai.provider.name": "openai-compatible"
                        if name != "extractive-v1" else "local",
                        "gen_ai.request.model": name}) as sp:
                    result = self.breakers[name].call(
                        lambda m=model: m.invoke(messages, config={"callbacks": callbacks or []}))
                    usage = getattr(result, "usage_metadata", None) or {}
                    sp.set_attributes({
                        GEN_AI_INPUT_TOKENS: usage.get("input_tokens", 0),
                        GEN_AI_OUTPUT_TOKENS: usage.get("output_tokens", 0),
                        "rag.latency_ms": round((time.perf_counter() - started) * 1000, 2),
                    })
                    cost = _COST_PER_1K.get(name, 0.0) * (
                        usage.get("input_tokens", 0) + usage.get("output_tokens", 0)) / 1000
                    record_metric("cost", cost, {"model": name})
                    return result, name, cost
            except Exception as exc:  # fail over to next provider
                last_exc = exc
                continue
        raise RuntimeError(f"all LLM providers failed: {last_exc}")
