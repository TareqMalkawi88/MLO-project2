
import os
import time
from contextlib import contextmanager

from prometheus_client import (
    Counter,
    Gauge,
    Histogram,
    REGISTRY,
    start_http_server,
)

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
    OTLPSpanExporter,
)
from opentelemetry.trace import Status, StatusCode


# --------------------------------------------------
# Configuration
# --------------------------------------------------

SERVICE_NAME = "breast-cancer-ai-agent"

OTLP_ENDPOINT = os.getenv(
    "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
    "http://localhost:4318/v1/traces",
)

METRICS_PORT = int(os.getenv("METRICS_PORT", "9101"))


# --------------------------------------------------
# OpenTelemetry Tracing
# --------------------------------------------------

resource = Resource.create({
    "service.name": SERVICE_NAME,
})

provider = TracerProvider(resource=resource)

otlp_exporter = OTLPSpanExporter(
    endpoint=OTLP_ENDPOINT
)

provider.add_span_processor(
    BatchSpanProcessor(otlp_exporter)
)

trace.set_tracer_provider(provider)

tracer = trace.get_tracer(SERVICE_NAME)


# --------------------------------------------------
# Prometheus Metrics
# --------------------------------------------------

REQUESTS = Counter(
    "agent_requests_total",
    "Total agent operations",
    ["component", "outcome"],
)

LATENCY = Histogram(
    "agent_operation_duration_seconds",
    "Duration of agent operations",
    ["component"],
    buckets=(
        0.1,
        0.5,
        1,
        2,
        5,
        10,
        20,
        30,
        40,
        60,
        90,
    ),
)

ERRORS = Counter(
    "agent_errors_total",
    "Total agent operation errors",
    ["component"],
)

TOKENS = Counter(
    "agent_tokens_total",
    "Total tokens reported by the LLM",
    ["token_type"],
)

TOOL_CALLS = Counter(
    "agent_tool_calls_total",
    "Total prediction tool calls",
    ["tool", "outcome"],
)

IN_PROGRESS = Gauge(
    "agent_operations_in_progress",
    "Number of operations currently running",
)


# --------------------------------------------------
# Metrics Server
# --------------------------------------------------

_metrics_started = False


def start_metrics_server():
    """Start the Prometheus metrics HTTP endpoint."""

    global _metrics_started

    if not _metrics_started:
        start_http_server(
            METRICS_PORT,
            registry=REGISTRY,
        )
        
        import os
        print("[METRICS PID]", os.getpid(), flush=True)
        _metrics_started = True
        print(
            f"[METRICS] Prometheus endpoint: "
            f"http://localhost:{METRICS_PORT}/metrics",
            flush=True,
        )


# --------------------------------------------------
# Operation Tracing and Metrics
# --------------------------------------------------

@contextmanager
def track_operation(component: str):
    """
    Trace an operation and record its duration,
    request count, errors and active operations.

    Do not pass patient features or user messages
    as span attributes.
    """

    start_time = time.perf_counter()
    outcome = "success"

    IN_PROGRESS.inc()

    with tracer.start_as_current_span(component) as span:
        try:
            yield span

        except Exception as exc:
            outcome = "error"

            span.record_exception(exc)
            span.set_status(
                Status(StatusCode.ERROR)
            )

            ERRORS.labels(
                component=component
            ).inc()

            raise

        finally:
            duration = time.perf_counter() - start_time

            LATENCY.labels(
                component=component
            ).observe(duration)

            REQUESTS.labels(
                component=component,
                outcome=outcome,
            ).inc()

            IN_PROGRESS.dec()


# --------------------------------------------------
# LLM Token Monitoring
# --------------------------------------------------

def record_llm_tokens(response):
    """
    Record actual token counts returned by Ollama.
    No token counts are estimated.
    """

    prompt_tokens = getattr(
        response,
        "prompt_eval_count",
        None,
    )

    completion_tokens = getattr(
        response,
        "eval_count",
        None,
    )

    if isinstance(prompt_tokens, int) and prompt_tokens >= 0:
        TOKENS.labels(
            token_type="prompt"
        ).inc(prompt_tokens)

    if isinstance(completion_tokens, int) and completion_tokens >= 0:
        TOKENS.labels(
            token_type="completion"
        ).inc(completion_tokens)


# --------------------------------------------------
# Tool Monitoring
# --------------------------------------------------

def record_tool_call(outcome: str):
    TOOL_CALLS.labels(
        tool="predict_breast_cancer",
        outcome=outcome,
    ).inc()
