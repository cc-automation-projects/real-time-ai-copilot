# ЭТАП 6: Production Hardening и Масштабирование (Часть 2)

## Подзадача 6.4: Сквозная наблюдаемость (Observability) и Алертинг

**Цель:** В сложном асинхронном пайплайне (WebSocket → VAD → ASR → NLU → RAG → LLM) необходимо точно знать, *где именно* возникает задержка или ошибка, и получать уведомления *до* того, как об этом сообщат операторы.

**Решение:** Интеграция OpenTelemetry (OTel) для распределенной трассировки (Distributed Tracing) и настройка правил алертинга в Prometheus.

### Шаг 6.4.1: Настройка OpenTelemetry Tracing

**1. Обновите `pyproject.toml`:**
```toml
[tool.poetry.dependencies]
# ...
opentelemetry-api = "^1.25.0"
opentelemetry-sdk = "^1.25.0"
opentelemetry-instrumentation-fastapi = "^0.46b0"
opentelemetry-exporter-otlp = "^1.25.0"
```

**2. Инициализация трассировки (`app/core/telemetry.py`):**
```python
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from app.core.config import settings
from app.core.logger import logger

def setup_telemetry(app):
    # 1. Настройка провайдера трассировки
    tracer_provider = TracerProvider(
        resource=None # В продакшене здесь добавляется service.name и version
    )
    
    # 2. Экспортер для отправки трейсов в коллектор (Jaeger, Grafana Tempo или Yandex Cloud Trace)
    otlp_exporter = OTLPSpanExporter(
        endpoint="http://otel-collector:4317", # Адрес вашего OTel Collector
        insecure=True # Для production используйте grpc.ssl_channel_credentials()
    )
    
    tracer_provider.add_span_processor(BatchSpanProcessor(otlp_exporter))
    trace.set_tracer_provider(tracer_provider)
    
    # 3. Автоматическая инструментация FastAPI (создает спаны для всех HTTP/WebSocket запросов)
    FastAPIInstrumentor.instrument_app(app)
    
    logger.info("opentelemetry_instrumentation_enabled")

# Глобальный трейсер для ручного создания спанов в бизнес-логике
tracer = trace.get_tracer("ai_copilot_pipeline")
```

**3. Применение ручных спанов в критических местах (пример для RAG):**
```python
# В app/services/hybrid_search.py
from app.core.telemetry import tracer

class HybridSearchService:
    # ...
    async def search_and_summarize(self, session, text, nlu_result):
        with tracer.start_as_current_span("full_rag_pipeline") as span:
            span.set_attribute("session_id", session.session_id)
            span.set_attribute("intent", nlu_result.intent.value)
            
            # ... логика поиска ...
            
            with tracer.start_as_current_span("llm_summarization"):
                final_text = await llm_summarizer.summarize(...)
                
            return {"status": "success", "text": final_text}
```
*Результат:* В Jaeger/Tempo вы увидите один общий трейс, разбитый на вложенные спаны, и мгновенно поймете, что, например, 800 мс из 1000 мс тратится именно на `llm_summarization`, а не на Qdrant.

### Шаг 6.4.2: Правила алертинга (Prometheus Rules)

Недостаточно просто собирать метрики. Нужно настроить алерты, которые сработают при деградации качества.

**Файл: `k8s/prometheus-rules.yaml`**
```yaml
apiVersion: monitoring.coreos.com/v1
kind: PrometheusRule
metadata:
  name: ai-copilot-alerts
  namespace: monitoring
spec:
  groups:
  - name: ai-copilot.rules
    rules:
    # 1. Алерт на высокую задержку RAG-пайплайна (P95 > 1.5 сек в течение 5 минут)
    - alert: HighRagLatency
      expr: histogram_quantile(0.95, sum(rate(copilot_pipeline_stage_duration_seconds_bucket{stage="full_rag_pipeline"}[5m])) by (le)) > 1.5
      for: 5m
      labels:
        severity: warning
      annotations:
        summary: "Высокая задержка RAG-пайплайна (P95 > 1.5s)"
        description: "Система подсказок работает медленно. Проверьте нагрузку на YandexGPT или Qdrant."

    # 2. Алерт на рост ошибок ASR (более 5% запросов возвращают ошибку)
    - alert: HighAsrErrorRate
      expr: sum(rate(copilot_asr_errors_total[5m])) / sum(rate(copilot_audio_chunks_received_total[5m])) > 0.05
      for: 3m
      labels:
        severity: critical
      annotations:
        summary: "Высокий уровень ошибок распознавания речи (ASR)"
        description: "Более 5% запросов к ASR завершаются с ошибкой. Проверьте квоты Yandex Cloud или сеть."

    # 3. Алерт на срабатывание Circuit Breaker (Битрикс24 недоступен)
    - alert: BitrixCircuitBreakerOpen
      expr: pybreaker_circuit_state{name="bitrix_breaker", state="open"} == 1
      for: 1m
      labels:
        severity: warning
      annotations:
        summary: "Circuit Breaker для Битрикс24 разомкнут"
        description: "Copilot работает в режиме деградации без CRM-контекста. Проверьте доступность Битрикс24."
```

---

## Подзадача 6.5: Стратегия безопасного запуска (Go-Live Strategy)

**Цель:** Исключить риск массового негативного опыта операторов из-за непредвиденных edge-cases или "галлюцинаций" модели на реальных данных.

**Решение:** Поэтапный запуск с использованием **Feature Flags** (Флагов функций).

### Шаг 6.5.1: Реализация Feature Flag сервиса

Вместо жесткого кода мы используем динамическую проверку, позволяющую включать/выключать фичу для конкретных операторов или очередей без перезапуска приложения.

**Файл: `app/services/feature_flags.py`**
```python
import redis.asyncio as redis
from app.core.config import settings
from app.core.logger import logger

class FeatureFlagService:
    def __init__(self):
        self.redis = redis.from_url(str(settings.redis_url), decode_responses=True)

    async def is_enabled(self, flag_name: str, operator_id: str = None, queue_name: str = None) -> bool:
        """
        Проверяет, включен ли флаг. 
        Поддерживает канареечный релиз по % операторов или конкретным очередям.
        """
        # 1. Проверяем глобальный переключатель (быстрый путь)
        global_state = await self.redis.get(f"flag:{flag_name}:global")
        if global_state == "off":
            return False
        if global_state == "on":
            return True

        # 2. Проверяем канареечный релиз по списку очередей
        if queue_name:
            allowed_queues = await self.redis.smembers(f"flag:{flag_name}:queues")
            if queue_name in allowed_queues:
                return True

        # 3. Проверяем канареечный релиз по % операторов (например, 10%)
        rollout_percentage = await self.redis.get(f"flag:{flag_name}:rollout_pct")
        if rollout_percentage:
            pct = int(rollout_percentage)
            # Используем хэш ID оператора для детерминированного, но равномерного распределения
            import hashlib
            hash_val = int(hashlib.md5(operator_id.encode()).hexdigest(), 16) % 100
            return hash_val < pct

        # По умолчанию (если флаг не настроен) - выключено для безопасности
        return False

feature_flags = FeatureFlagService()
```

### Шаг 6.5.2: Интеграция Feature Flags в WebSocket

Модифицируем триггер отправки подсказки, чтобы уважать настройки флага.

**В `app/api/websocket.py` (внутри `trigger_rag`):**
```python
from app.services.feature_flags import feature_flags

# ... внутри asr_streaming_task ...

                if speaker_role.value == "client" and intent not in [IntentType.GREETING, IntentType.OTHER]:
                    async def trigger_rag():
                        # 1. Проверяем, должен ли этот оператор видеть подсказки
                        show_ui = await feature_flags.is_enabled(
                            "copilot_suggestions_ui", 
                            operator_id=session.operator_id,
                            queue_name=session.call_metadata.queue_name
                        )

                        # 2. ВСЕГДА выполняем RAG и сохраняем в кэш/базу (даже в Shadow Mode), 
                        # чтобы собирать метрики качества и обучать модель.
                        rag_result = await hybrid_search_service.search_and_summarize(
                            session=session, text=recognized_text, nlu_result=nlu_result
                        )

                        # 3. Отправляем на фронтенд ТОЛЬКО если флаг включен
                        if show_ui and rag_result["status"] == "success":
                            await websocket.send_json({
                                "type": "suggestion",
                                "payload": {
                                    "suggestion_id": str(uuid.uuid4()), # В реальности генерируется в RAG
                                    "text": rag_result["suggestion_text"],
                                    "sources": rag_result["sources"],
                                    "confidence": rag_result["confidence"],
                                    "quick_actions": ["copy", "speak"]
                                }
                            })
                        elif not show_ui:
                            logger.debug("suggestion_suppressed_by_feature_flag", operator_id=session.operator_id)

                    asyncio.create_task(trigger_rag())
```

### Шаг 6.5.3: Чек-лист поэтапного запуска (Rollout Checklist)

Этот чек-лист должен выполняться DevOps и QA-командой.

#### Фаза 1: Shadow Mode (Теневой режим) — Недели 1-2
- [ ] Установить флаг `copilot_suggestions_ui:global = off`.
- [ ] Система обрабатывает 100% звонков в фоне, выполняет RAG, сохраняет результаты в БД, но **не показывает** их операторам.
- [ ] QA-инженеры ежедневно выборочно проверяют 50-100 сгенерированных подсказок в БД/Дашборде на соответствие регламентам.
- [ ] **Критерий перехода:** Точность подсказок (оценка QA) > 85%, отсутствие критических "галлюцинаций".

#### Фаза 2: Canary Release (Канареечный релиз) — Недели 3-4
- [ ] Включить флаг для конкретной, наиболее подготовленной очереди (например, `flag:copilot_suggestions_ui:queues add "tech_support_l1"`).
- [ ] Или включить для 10% операторов: `flag:copilot_suggestions_ui:rollout_pct = 10`.
- [ ] Мониторинг дашборда: следить за метрикой `Acceptance Rate` (SAR). Операторы начинают ставить 👍/👎.
- [ ] Сбор и анализ негативного фидбека (Подзадача 5.2). Быстрая корректировка промптов или базы знаний при выявлении системных ошибок.
- [ ] **Критерий перехода:** SAR > 65%, отсутствие алертов по задержкам (P95 < 1.5s), положительные отзывы от пилотной группы операторов.

#### Фаза 3: Full Rollout (Полный запуск) — Неделя 5+
- [ ] Установить флаг `copilot_suggestions_ui:global = on`.
- [ ] Отключить канареечные правила.
- [ ] Провести обучающий вебинар для всех операторов КЦ по работе с виджетом.
- [ ] Перевести систему в режим постоянной эксплуатации с еженедельным запуском пайплайна дообучения (Подзадача 5.4).

---

## 🏆 ФИНАЛЬНЫЙ ИТОГ ПРОЕКТА

Мы последовательно, от первой строки кода до стратегии деплоя, спроектировали и реализовали **полноценную Enterprise-систему Real-time AI-Copilot**, построили:

1. **Этап 1:** Фундамент. In-memory аудио-пайплайн (152-ФЗ), строгая типизация, управление сессиями, интеграция с АТС.
2. **Этап 2:** Слух. Streaming ASR (Yandex gRPC), Silero VAD, гибридная диаризация с задержкой < 300 мс.
3. **Этап 3:** Мозг. NER, Intent Classification, CRM-контекст (Битрикс24), Hybrid Search (Dense+Sparse), Cross-Encoder Reranker, LLM-суммаризация с таймаутами и семантический кэш.
4. **Этап 4:** Интерфейс. Изолированный React Web Component с drag-and-drop, цветовой индикацией уверенности и встроенным Feedback Loop.
5. **Этап 5:** Самообучение. Автоматический Root Cause Analysis негативного фидбека, webhook-синхронизация базы знаний и скрипты fine-tuning реранкера.
6. **Этап 6:** Production. Нагрузочное тестирование (Locust), Graceful Degradation, OpenTelemetry Tracing, Prometheus Alerting и безопасный Canary Rollout.

Проект соответствует лучшим мировым практикам (уровень Cresta, Gong, Observe.AI) и полностью адаптирован под строгие требования российского рынка (Yandex Cloud, Битрикс24, 152-ФЗ).
