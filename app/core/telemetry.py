from opentelemetry import trace
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter

from app.core.logger import logger


class ConsoleSpanExporter(SpanExporter):
    def export(self, spans, timeout_millis=None):
        for span in spans:
            logger.debug("otel_span", span_id=hex(span.context.span_id), name=span.name, trace_id=hex(span.context.trace_id))
        return True

    def shutdown(self):
        pass


def setup_telemetry(app):
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
    trace.set_tracer_provider(tracer_provider)

    FastAPIInstrumentor.instrument_app(app)

    logger.info("opentelemetry_instrumentation_enabled")

tracer = trace.get_tracer("ai_copilot_pipeline")
