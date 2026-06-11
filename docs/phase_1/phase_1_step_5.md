В production-системе, обрабатывающей аудио в реальном времени, вы не можете полагаться на догадки. Вы должны точно знать: сколько времени занимает сохранение в Redis, как часто переполняется аудио-буфер и сколько активных операторов сейчас онлайн. Мы внедрим профессиональную систему наблюдаемости (Observability).

---

## Шаг 1.5.1: Определение метрик Prometheus

Мы создадим централизованный файл для всех метрик. Это предотвратит дублирование и упростит их экспорт.

**Файл: `app/core/metrics.py`**
```python
from prometheus_client import Counter, Histogram, Gauge, CollectorRegistry

# Создаем собственный реестр, чтобы не смешивать наши метрики с дефолтными метриками Python
registry = CollectorRegistry()

# 1. Счетчики (Counter): только растут, используются для подсчета событий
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

# 2. Измерители (Gauge): могут расти и падать, используются для текущего состояния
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

# 3. Гистограммы (Histogram): измеряют распределение значений (например, время выполнения)
# buckets определяют границы корзин (в секундах)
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
```

---

## Шаг 1.5.2: Декоратор для измерения задержек (Latency Tracking)

Чтобы не засорять бизнес-логику кодом измерения времени, мы создадим универсальный асинхронный декоратор. Он будет измерять время выполнения функции, записывать его в Prometheus и логировать через `structlog`.

**Файл: `app/core/utils/performance.py`**
```python
import time
import functools
from typing import Any, Callable, TypeVar
from app.core.logger import logger
from app.core.metrics import PIPELINE_STAGE_DURATION, REDIS_OPERATION_DURATION
from app.core.context import session_id_var

F = TypeVar('F', bound=Callable[..., Any])

def measure_latency(stage_name: str, metric_type: str = "pipeline") -> Callable[[F], F]:
    """
    Декоратор для измерения времени выполнения асинхронных функций.
    
    Args:
        stage_name: Название этапа (например, "redis_save", "vad_processing")
        metric_type: "pipeline" или "redis" для выбора нужной гистограммы
    """
    def decorator(func: F) -> F:
        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            start_time = time.perf_counter()
            session_id = session_id_var.get() or "unknown"
            
            try:
                result = await func(*args, **kwargs)
                return result
            finally:
                duration = time.perf_counter() - start_time
                
                # 1. Запись в Prometheus
                if metric_type == "redis":
                    REDIS_OPERATION_DURATION.labels(operation=stage_name).observe(duration)
                else:
                    PIPELINE_STAGE_DURATION.labels(stage=stage_name, session_id=session_id).observe(duration)
                
                # 2. Логирование, если операция заняла подозрительно много времени (> 100мс)
                if duration > 0.1:
                    logger.warning(
                        "slow_operation_detected",
                        stage=stage_name,
                        duration_sec=round(duration, 4),
                        session_id=session_id
                    )
                    
        return wrapper # type: ignore
    return decorator
```

---

## Шаг 1.5.3: Интеграция метрик в существующие компоненты

Теперь "прошьем" наши метрики и декоратор в код, который мы написали ранее.

**1. Обновляем `app/services/session.py` (добавляем измерение Redis):**
```python
# ... в начале файла добавляем импорт:
from app.core.utils.performance import measure_latency

class SessionManager:
    # ... (предыдущий код __init__ и т.д.)

    @measure_latency(stage_name="redis_setex", metric_type="redis")
    async def _save(self, session: "CopilotSession") -> None:
        key = f"{self.key_prefix}{session.session_id}"
        try:
            await self.redis.setex(
                key,
                self.ttl_seconds,
                session.model_dump_json()
            )
        except redis.RedisError as e:
            logger.error("redis_save_error", session_id=session.session_id, error=str(e))
            raise

    @measure_latency(stage_name="redis_get", metric_type="redis")
    async def get_session(self, session_id: str) -> Optional["CopilotSession"]:
        # ... (остальной код метода без изменений)
```

**2. Обновляем `app/services/audio_buffer.py` (добавляем счетчики дропов):**
```python
# ... в начале файла добавляем импорт:
from app.core.metrics import AUDIO_CHUNKS_DROPPED_TOTAL, ACTIVE_AUDIO_BUFFERS

class AudioRingBuffer:
    # ... (в методе append, внутри цикла while, где происходит удаление):
                oldest_chunk = self._buffer.popleft()
                self._current_duration_ms -= oldest_chunk.duration_ms
                self.chunks_dropped += 1
                
                # НОВАЯ СТРОКА: Инкрементируем метрику Prometheus
                AUDIO_CHUNKS_DROPPED_TOTAL.labels(session_id=self.session_id).inc()
                
                if self.chunks_dropped % 100 == 0:
                    logger.debug(...)

class AudioBufferRegistry:
    # ... (в методе get_or_create):
    async def get_or_create(self, session_id: str) -> AudioRingBuffer:
        async with self._lock:
            is_new = session_id not in self._buffers
            if is_new:
                self._buffers[session_id] = AudioRingBuffer(...)
                # НОВАЯ СТРОКА: Обновляем Gauge активных буферов
                ACTIVE_AUDIO_BUFFERS.set(len(self._buffers))
            return self._buffers[session_id]
            
    # ... (в методе remove):
    async def remove(self, session_id: str) -> None:
        async with self._lock:
            if session_id in self._buffers:
                await self._buffers[session_id].clear()
                del self._buffers[session_id]
                # НОВАЯ СТРОКА: Обновляем Gauge
                ACTIVE_AUDIO_BUFFERS.set(len(self._buffers))
```

---

## Шаг 1.5.4: Экспорт метрик и управление соединениями в FastAPI

Нам нужно сделать метрики доступными для Prometheus и отслеживать количество активных WebSocket-соединений.

**1. Обновляем `app/main.py`:**
```python
from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware
from app.core.config import settings
from app.core.logger import setup_logger, logger
from app.api.websocket import router as ws_router
from app.services.audio_buffer import audio_buffer_registry
from app.core.metrics import registry # <--- ИМПОРТ РЕЕСТРА

@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logger()
    logger.info("application_starting", host=settings.app_host, port=settings.app_port)
    await audio_buffer_registry.start_background_cleanup()
    yield
    logger.info("application_shutting_down")
    await audio_buffer_registry.stop_background_cleanup()

def create_app() -> FastAPI:
    app = FastAPI(
        title="AI Copilot WebSocket Server",
        version="0.1.0",
        lifespan=lifespan,
        docs_url="/docs" if settings.app_env != "production" else None,
    )
    
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if settings.app_env == "development" else [],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    app.include_router(ws_router)
    
    # НОВЫЙ ЭНДПОИНТ: Экспорт метрик для Prometheus
    @app.get("/metrics")
    async def metrics_endpoint():
        from prometheus_client import generate_latest
        return Response(
            content=generate_latest(registry),
            media_type="text/plain; version=0.0.4; charset=utf-8"
        )
    
    return app

app = create_app()
# ... (остальной код запуска uvicorn)
```

**2. Обновляем `app/api/websocket.py` (учет соединений):**
```python
# ... импорты
from app.core.metrics import (
    ACTIVE_WEBSOCKET_CONNECTIONS, 
    WEBSOCKET_CONNECTIONS_TOTAL,
    AUDIO_CHUNKS_RECEIVED_TOTAL
)

@router.websocket("/ws/copilot")
async def copilot_websocket_endpoint(
    websocket: WebSocket,
    operator_id: str = Query(...),
    call_id: str = Query(...),
    auth_token: str = Query(...),
    client_phone: str = Query(None)
):
    # ... (валидация и создание сессии как в 1.3)
    
    try:
        await websocket.accept()
        
        # НОВЫЕ СТРОКИ: Обновляем метрики соединений
        ACTIVE_WEBSOCKET_CONNECTIONS.inc()
        WEBSOCKET_CONNECTIONS_TOTAL.inc()
        logger.info("websocket_connection_accepted", session_id=session_id)

        sequence = 0
        while True:
            data = await websocket.receive_bytes()
            if not data:
                continue

            sequence += 1
            duration_ms = (len(data) / 32000) * 1000
            
            await buffer.append(data=data, duration_ms=duration_ms)
            
            # НОВАЯ СТРОКА: Считаем полученные чанки по оператору
            AUDIO_CHUNKS_RECEIVED_TOTAL.labels(operator_id=operator_id).inc()

    except WebSocketDisconnect:
        logger.info("websocket_disconnected_by_client", session_id=session_id)
    except Exception as e:
        logger.error("websocket_unexpected_error", session_id=session_id, error=str(e), exc_info=True)
    finally:
        # НОВАЯ СТРОКА: Уменьшаем счетчик активных соединений при выходе
        ACTIVE_WEBSOCKET_CONNECTIONS.dec()
        
        await audio_buffer_registry.remove(session_id)
        await session_manager.delete_session(session_id)
        clear_session_context()
        logger.info("websocket_connection_cleanup_complete", session_id=session_id)
```

---

## Шаг 1.5.5: Проверка и валидация

Теперь наша система полностью "прозрачна". Давайте проверим, как это работает.

1. Запустите приложение: `poetry run python -m app.main`
2. Откройте браузер или используйте `curl` для проверки эндпоинта метрик:
   ```bash
   curl http://localhost:8000/metrics
   ```
   Вы должны увидеть вывод в формате Prometheus, включающий наши кастомные метрики, например:
   ```text
   # HELP copilot_active_websocket_connections Текущее количество активных WebSocket соединений
   # TYPE copilot_active_websocket_connections gauge
   copilot_active_websocket_connections 0.0
   
   # HELP copilot_pipeline_stage_duration_seconds Время выполнения различных этапов пайплайна
   # TYPE copilot_pipeline_stage_duration_seconds histogram
   ...
   ```
3. Запустите тестовый скрипт из Шага 1.3.4 (`tests/smoke/test_session.py`).
4. Снова выполните `curl http://localhost:8000/metrics`. Теперь вы увидите:
   - `copilot_active_websocket_connections` изменится (и вернется к 0 после завершения скрипта).
   - `copilot_audio_chunks_received_total{operator_id="op_999"}` увеличится.
   - `copilot_redis_operation_duration_seconds_bucket{operation="redis_setex",...}` запишет время сохранения сессии.

---

## Что мы достигли в Подзадаче 1.5:

1. ✅ **Полная наблюдаемость (Observability)**: Мы точно знаем, что происходит внутри системы. Любая аномальная задержка (>100мс) автоматически логируется как `warning`.
2. ✅ **Готовность к мониторингу**: Метрики структурированы по стандартам Prometheus (Counter, Gauge, Histogram) и готовы к скрапингу.
3. ✅ **Нулевой оверхед для бизнес-логики**: Благодаря декоратору `@measure_latency`, код методов `SessionManager` остался чистым и читаемым, а сбор метрик происходит автоматически.
4. ✅ **Контроль утечек**: Метрика `ACTIVE_AUDIO_BUFFERS` и `ACTIVE_WEBSOCKET_CONNECTIONS` позволяет мгновенно заметить в Grafana, если соединения "зависают" и не очищаются.

**Этап 1 (Фундамент и Инфраструктура) полностью завершен.** Мы построили надежный, типизированный, безопасный (152-ФЗ) и наблюдаемый каркас.
