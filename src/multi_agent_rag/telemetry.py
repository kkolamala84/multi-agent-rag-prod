"""OpenTelemetry traces/metrics + structured JSON logs.

GenAI semantic conventions are still Development upstream, so attribute names
live in this one module (see docs/RESEARCH.md). Content capture is opt-in;
by default spans carry hashes, lengths, IDs and scores only.
"""
from __future__ import annotations

import json
import logging
import sys
import time
from contextlib import contextmanager

from opentelemetry import metrics, trace
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from .redaction import redact

# --- GenAI semconv attribute names (pinned here; upstream still evolving) ---
GEN_AI_OPERATION = "gen_ai.operation.name"
GEN_AI_PROVIDER = "gen_ai.provider.name"
GEN_AI_REQUEST_MODEL = "gen_ai.request.model"
GEN_AI_RESPONSE_MODEL = "gen_ai.response.model"
GEN_AI_AGENT_NAME = "gen_ai.agent.name"
GEN_AI_CONVERSATION_ID = "gen_ai.conversation.id"
GEN_AI_TOOL_NAME = "gen_ai.tool.name"
GEN_AI_TOOL_CALL_ID = "gen_ai.tool.call.id"
GEN_AI_INPUT_TOKENS = "gen_ai.usage.input_tokens"
GEN_AI_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
GEN_AI_TEMPERATURE = "gen_ai.request.temperature"

_in_memory = InMemorySpanExporter()
_metric_reader = InMemoryMetricReader()
_configured = False
_instruments: dict = {}


def setup_telemetry(settings) -> InMemorySpanExporter:
    global _configured
    if _configured:
        return _in_memory
    resource = Resource.create({"service.name": settings.service_name,
                                "deployment.environment": settings.env})
    provider = TracerProvider(resource=resource)
    # Always capture in-memory (bounded by exporter) so evals can assert spans;
    # production export goes through the Collector, never blocking requests.
    provider.add_span_processor(SimpleSpanProcessor(_in_memory))
    if settings.otel_exporter == "otlp":
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        provider.add_span_processor(BatchSpanProcessor(
            OTLPSpanExporter(endpoint=settings.otel_endpoint)))
    elif settings.otel_exporter == "console":
        from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    trace.set_tracer_provider(provider)
    metrics.set_meter_provider(MeterProvider(resource=resource, metric_readers=[_metric_reader]))
    meter = metrics.get_meter("multi_agent_rag")
    _instruments.update(
        requests=meter.create_counter("rag.requests", description="Chat requests"),
        latency=meter.create_histogram("rag.request.duration", unit="ms"),
        tokens=meter.create_counter("rag.tokens", description="Tokens by direction"),
        cost=meter.create_counter("rag.cost.usd", description="Estimated LLM cost"),
        abstentions=meter.create_counter("rag.abstentions"),
        tool_errors=meter.create_counter("rag.tool.errors"),
        checkpoint_resumes=meter.create_counter("rag.checkpoint.resumes"),
        retrieval_score=meter.create_histogram("rag.retrieval.best_score"),
        context_overflow=meter.create_counter("rag.context.overflow"),
    )
    _configured = True
    return _in_memory


def get_tracer():
    return trace.get_tracer("multi_agent_rag")


def record_metric(name: str, value: float, attrs: dict | None = None) -> None:
    inst = _instruments.get(name)
    if inst is None:
        return
    try:
        if hasattr(inst, "add"):
            inst.add(value, attrs or {})
        else:
            inst.record(value, attrs or {})
    except Exception:
        pass  # telemetry must never break the request path


def current_trace_id() -> str:
    ctx = trace.get_current_span().get_span_context()
    return format(ctx.trace_id, "032x") if ctx and ctx.trace_id else ""


@contextmanager
def span(name: str, attributes: dict | None = None, kind=None):
    tracer = get_tracer()
    kwargs = {"kind": kind} if kind is not None else {}
    with tracer.start_as_current_span(name, **kwargs) as sp:
        if attributes:
            sp.set_attributes({k: v for k, v in attributes.items() if v is not None})
        try:
            yield sp
        except Exception as exc:
            sp.set_attribute("error.type", type(exc).__name__)
            sp.record_exception(exc)
            raise


def finished_spans() -> list[dict]:
    """Span records for eval assertions (name, parent, attributes, trace id)."""
    out = []
    for sp in _in_memory.get_finished_spans():
        out.append({
            "name": sp.name,
            "trace_id": format(sp.context.trace_id, "032x"),
            "span_id": format(sp.context.span_id, "016x"),
            "parent_span_id": format(sp.parent.span_id, "016x") if sp.parent else None,
            "attributes": dict(sp.attributes or {}),
            "duration_ms": (sp.end_time - (sp.start_time or sp.end_time)) / 1e6 if sp.end_time else 0,
        })
    return out


def clear_spans() -> None:
    _in_memory.clear()


class JsonLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        ctx = trace.get_current_span().get_span_context()
        payload = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "msg": redact(record.getMessage()),
            "trace_id": format(ctx.trace_id, "032x") if ctx and ctx.trace_id else None,
            "span_id": format(ctx.span_id, "016x") if ctx and ctx.span_id else None,
        }
        for key in ("tenant_id", "thread_id", "agent", "tool", "event"):
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        return json.dumps(payload)


def setup_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonLogFormatter())
    root = logging.getLogger("multi_agent_rag")
    root.handlers = [handler]
    root.setLevel(level)
    root.propagate = False
