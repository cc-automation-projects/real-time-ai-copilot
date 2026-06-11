from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

registry = CollectorRegistry()

AUDIO_CHUNKS_RECEIVED_TOTAL = Counter(
    "copilot_audio_chunks_received_total",
    "Общее количество полученных аудио-чанков",
    ["operator_id"],
    registry=registry
)

AUDIO_CHUNKS_DROPPED_TOTAL = Counter(
    "copilot_audio_chunks_dropped_total",
    "Количество аудио-чанков, отброшенных из-за переполнения буфера",
    ["session_id"],
    registry=registry
)

WEBSOCKET_CONNECTIONS_TOTAL = Counter(
    "copilot_websocket_connections_total",
    "Общее количество установленных WebSocket соединений",
    registry=registry
)

ACTIVE_WEBSOCKET_CONNECTIONS = Gauge(
    "copilot_active_websocket_connections",
    "Текущее количество активных WebSocket соединений",
    registry=registry
)

ACTIVE_AUDIO_BUFFERS = Gauge(
    "copilot_active_audio_buffers",
    "Текущее количество активных аудио-буферов в памяти",
    registry=registry
)

PIPELINE_STAGE_DURATION = Histogram(
    "copilot_pipeline_stage_duration_seconds",
    "Время выполнения различных этапов пайплайна",
    ["stage", "session_id"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
    registry=registry
)

REDIS_OPERATION_DURATION = Histogram(
    "copilot_redis_operation_duration_seconds",
    "Время выполнения операций с Redis",
    ["operation"],
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1),
    registry=registry
)
