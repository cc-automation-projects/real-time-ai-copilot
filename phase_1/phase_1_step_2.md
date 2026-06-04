Это критически важный компонент для соблюдения 152-ФЗ. Мы создадим высокопроизводительный кольцевой буфер, который хранит аудио *исключительно* в оперативной памяти, автоматически удаляет старые данные при переполнении и имеет механизм защиты от утечек памяти (OOM), если соединение оборвалось некорректно.

---

## Шаг 1.2.1: Модель аудио-чанка

Для эффективности мы будем использовать `dataclass` вместо Pydantic для чанков, так как они создаются сотни раз в секунду, и нам нужна максимальная скорость без оверхеда на валидацию.

**Файл: `app/models/audio.py`**
```python
import time
from dataclasses import dataclass
from typing import Optional

@dataclass
class AudioChunk:
    """
    Представляет собой фрагмент сырого аудио.
    ВАЖНО: Поле `data` содержит сырые байты и НИКОГДА не сохраняется на диск.
    """
    session_id: str
    sequence_number: int
    data: bytes
    duration_ms: float
    timestamp: float = time.time()
    
    # Опциональные метаданные, которые будут добавлены позже (VAD, ASR)
    is_speech: Optional[bool] = None
    energy_level: Optional[float] = None
```

---

## Шаг 1.2.2: Реализация In-Memory Ring Buffer

Мы используем `collections.deque`, так как это наиболее эффективная структура данных в Python для операций добавления/удаления с концов (O(1)). Мы будем контролировать размер не по количеству элементов, а по **общей длительности аудио**, чтобы гарантировать фиксированный временной窗口 (например, 60 секунд).

**Файл: `app/services/audio_buffer.py`**
```python
import asyncio
import time
from collections import deque
from typing import Optional

from app.core.logger import logger
from app.models.audio import AudioChunk
from app.core.config import settings

class AudioRingBuffer:
    """
    Кольцевой буфер для хранения аудио исключительно в оперативной памяти.
    Гарантирует, что общий объем хранимого аудио не превышает max_duration_sec.
    """
    
    def __init__(self, session_id: str, max_duration_sec: float):
        self.session_id = session_id
        self.max_duration_sec = max_duration_sec
        
        self._buffer: deque[AudioChunk] = deque()
        self._current_duration_ms: float = 0.0
        self._sequence_counter: int = 0
        
        # Статистика для мониторинга (Prometheus)
        self.chunks_received: int = 0
        self.bytes_received: int = 0
        self.chunks_dropped: int = 0
        
        self._lock = asyncio.Lock()
        self.last_access_time: float = time.time()
        
        logger.info(
            "audio_buffer_created", 
            session_id=session_id, 
            max_duration_sec=max_duration_sec
        )

    async def append(self, data: bytes, duration_ms: float) -> AudioChunk:
        """
        Добавляет новый аудио-чанк в буфер.
        Если буфер переполняется, старые чанки безвозвратно удаляются.
        """
        async with self._lock:
            self.last_access_time = time.time()
            self._sequence_counter += 1
            
            chunk = AudioChunk(
                session_id=self.session_id,
                sequence_number=self._sequence_counter,
                data=data,
                duration_ms=duration_ms
            )
            
            # Удаляем старые чанки, пока не освободим место для нового
            while (
                self._current_duration_ms + chunk.duration_ms > self.max_duration_sec * 1000 
                and len(self._buffer) > 0
            ):
                oldest_chunk = self._buffer.popleft()
                self._current_duration_ms -= oldest_chunk.duration_ms
                self.chunks_dropped += 1
                
                if self.chunks_dropped % 100 == 0:
                    logger.debug(
                        "buffer_overflow_managed", 
                        session_id=self.session_id, 
                        dropped_count=self.chunks_dropped
                    )
            
            # Добавляем новый чанк
            self._buffer.append(chunk)
            self._current_duration_ms += chunk.duration_ms
            
            # Обновляем статистику
            self.chunks_received += 1
            self.bytes_received += len(data)
            
            return chunk

    async def get_recent_audio(self, last_seconds: float) -> tuple[bytes, list[AudioChunk]]:
        """
        Извлекает аудио-данные за последние N секунд для передачи в VAD/ASR.
        Возвращает объединенные байты и список метаданных чанков.
        """
        async with self._lock:
            self.last_access_time = time.time()
            
            if not self._buffer:
                return b"", []
            
            target_ms = last_seconds * 1000
            collected_bytes = []
            collected_chunks = []
            current_ms = 0.0
            
            # Итерируемся с конца (от самых свежих данных)
            for chunk in reversed(self._buffer):
                if current_ms + chunk.duration_ms > target_ms:
                    # Если чанк превышает лимит, берем только его часть (упрощенно: берем весь, если это последний)
                    # Для продакшена можно сделать срез байтов, но для VAD/ASR лучше иметь полные чанки
                    pass
                
                collected_bytes.append(chunk.data)
                collected_chunks.append(chunk)
                current_ms += chunk.duration_ms
                
                if current_ms >= target_ms:
                    break
            
            # Разворачиваем обратно в хронологическом порядке
            collected_chunks.reverse()
            collected_bytes.reverse()
            
            # Эффективная конкатенация байтов
            return b"".join(collected_bytes), collected_chunks

    async def clear(self) -> None:
        """Полная очистка буфера и освобождение памяти."""
        async with self._lock:
            self._buffer.clear()
            self._current_duration_ms = 0.0
            logger.info("audio_buffer_cleared", session_id=self.session_id)

    def get_stats(self) -> dict:
        """Возвращает метрики буфера для экспорта в Prometheus."""
        return {
            "session_id": self.session_id,
            "current_duration_sec": round(self._current_duration_ms / 1000, 2),
            "chunks_received": self.chunks_received,
            "bytes_received": self.bytes_received,
            "chunks_dropped": self.chunks_dropped,
            "age_seconds": round(time.time() - self.last_access_time, 2)
        }


class AudioBufferRegistry:
    """
    Глобальный реестр всех активных аудио-буферов.
    Управляет жизненным циклом и предотвращает утечки памяти.
    """
    
    def __init__(self, cleanup_interval_sec: int = 60, max_inactive_sec: int = 300):
        self._buffers: dict[str, AudioRingBuffer] = {}
        self._lock = asyncio.Lock()
        self.cleanup_interval_sec = cleanup_interval_sec
        self.max_inactive_sec = max_inactive_sec
        self._cleanup_task: Optional[asyncio.Task] = None

    async def start_background_cleanup(self) -> None:
        """Запускает фоновую задачу очистки неактивных буферов."""
        if self._cleanup_task is None or self._cleanup_task.done():
            self._cleanup_task = asyncio.create_task(self._cleanup_loop())
            logger.info("audio_buffer_cleanup_task_started")

    async def stop_background_cleanup(self) -> None:
        """Останавливает фоновую задачу."""
        if self._cleanup_task and not self._cleanup_task.done():
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass
            logger.info("audio_buffer_cleanup_task_stopped")

    async def _cleanup_loop(self) -> None:
        """Периодически удаляет буферы неактивных сессий."""
        while True:
            try:
                await asyncio.sleep(self.cleanup_interval_sec)
                await self.cleanup_inactive()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("audio_buffer_cleanup_error", error=str(e))

    async def cleanup_inactive(self) -> int:
        """Удаляет буферы, к которым не обращались дольше max_inactive_sec."""
        now = time.time()
        to_remove = []
        
        async with self._lock:
            for session_id, buffer in self._buffers.items():
                if now - buffer.last_access_time > self.max_inactive_sec:
                    to_remove.append(session_id)
            
            for session_id in to_remove:
                await self._buffers[session_id].clear()
                del self._buffers[session_id]
                logger.warning(
                    "inactive_audio_buffer_removed", 
                    session_id=session_id,
                    inactive_for_sec=round(now - self._buffers.get(session_id, type('', (), {'last_access_time': 0})()).last_access_time, 2) # fallback для логирования
                )
        
        if to_remove:
            logger.info("inactive_buffers_cleaned", count=len(to_remove), remaining=len(self._buffers))
            
        return len(to_remove)

    async def get_or_create(self, session_id: str) -> AudioRingBuffer:
        """Получает существующий буфер или создает новый."""
        async with self._lock:
            if session_id not in self._buffers:
                self._buffers[session_id] = AudioRingBuffer(
                    session_id=session_id,
                    max_duration_sec=settings.max_audio_buffer_seconds
                )
            return self._buffers[session_id]

    async def get(self, session_id: str) -> Optional[AudioRingBuffer]:
        """Получает буфер без создания."""
        async with self._lock:
            buffer = self._buffers.get(session_id)
            if buffer:
                buffer.last_access_time = time.time()
            return buffer

    async def remove(self, session_id: str) -> None:
        """Явное удаление буфера при корректном завершении сессии."""
        async with self._lock:
            if session_id in self._buffers:
                await self._buffers[session_id].clear()
                del self._buffers[session_id]
                logger.info("audio_buffer_explicitly_removed", session_id=session_id)

    async def get_global_stats(self) -> dict:
        """Агрегированная статистика по всем буферам."""
        async with self._lock:
            total_buffers = len(self._buffers)
            total_bytes = sum(b.bytes_received for b in self._buffers.values())
            return {
                "active_buffers": total_buffers,
                "total_memory_bytes": total_bytes,
                "total_memory_mb": round(total_bytes / (1024 * 1024), 2)
            }

# Глобальный синглтон реестра
audio_buffer_registry = AudioBufferRegistry()
```

---

## Шаг 1.2.3: Интеграция с жизненным циклом приложения

Теперь мы должны подключить фоновую задачу очистки к `lifespan` нашего FastAPI приложения, чтобы она запускалась при старте и корректно останавливалась при завершении.

**Обновите файл `app/main.py`:**

```python
# ... предыдущие импорты ...
from app.services.audio_buffer import audio_buffer_registry

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    setup_logger()
    logger.info("application_starting", host=settings.app_host, port=settings.app_port)
    
    # ЗАПУСК ФОНОВОЙ ОЧИСТКИ БУФЕРОВ
    await audio_buffer_registry.start_background_cleanup()
    
    yield
    
    logger.info("application_shutting_down")
    # ОСТАНОВКА ФОНОВОЙ ОЧИСТКИ
    await audio_buffer_registry.stop_background_cleanup()

# ... остальной код main.py без изменений ...
```

---

## Шаг 1.2.4: Интеграция с WebSocket (Подзадача 1.1)

Теперь мы "оживим" наш WebSocket-эндпоинт, подключив его к созданному буферу.

**Обновите файл `app/api/websocket.py`:**

```python
import asyncio
import uuid
from fastapi import APIRouter, WebSocket, WebSocketDisconnect, Query
from app.core.logger import logger
from app.core.context import set_session_context, clear_session_context
from app.models.websocket import WSConnectionParams
from app.services.audio_buffer import audio_buffer_registry

router = APIRouter()

@router.websocket("/ws/copilot")
async def copilot_websocket_endpoint(
    websocket: WebSocket,
    operator_id: str = Query(..., description="ID оператора"),
    call_id: str = Query(..., description="ID звонка"),
    auth_token: str = Query(..., description="Токен авторизации")
):
    session_id = str(uuid.uuid4())
    
    if not auth_token.startswith("valid_"): 
        await websocket.close(code=4001, reason="Invalid auth token")
        return

    set_session_context(session_id=session_id, operator_id=operator_id, call_id=call_id)
    logger.info("websocket_connection_attempt")

    # Получаем или создаем буфер для этой сессии
    buffer = await audio_buffer_registry.get_or_create(session_id)

    try:
        await websocket.accept()
        logger.info("websocket_connection_accepted")

        sequence = 0
        while True:
            # Ожидаем бинарные данные. 
            # Предполагаем, что клиент отправляет чанки по 20мс (320 байт при 16kHz 16-bit mono)
            data = await websocket.receive_bytes()
            
            if not data:
                continue

            sequence += 1
            
            # Расчет длительности чанка в мс. 
            # Формула: (количество_байт / (sample_rate * channels * bytes_per_sample)) * 1000
            # Для 16kHz, 1 канал, 16-bit (2 байта): (len / (16000 * 1 * 2)) * 1000
            duration_ms = (len(data) / 32000) * 1000
            
            # Добавляем в In-Memory буфер
            await buffer.append(data=data, duration_ms=duration_ms)
            
            # Эмуляция: отправка подтверждения клиенту (в продакшене можно убрать для экономии трафика)
            # await websocket.send_text(f"ACK:{sequence}")

    except WebSocketDisconnect:
        logger.info("websocket_disconnected_by_client")
    except RuntimeError as e:
        logger.warning("websocket_runtime_error", error=str(e))
    except Exception as e:
        logger.error("websocket_unexpected_error", error=str(e), exc_info=True)
        try:
            await websocket.close(code=1011, reason="Internal server error")
        except Exception:
            pass
    finally:
        # КРИТИЧЕСКИ ВАЖНО: Явное удаление буфера при завершении сессии
        # Это предотвращает утечки памяти даже если фоновая задача еще не сработала
        await audio_buffer_registry.remove(session_id)
        logger.info("websocket_connection_cleanup_complete")
        clear_session_context()
```

---

## Шаг 1.2.5: Тестирование In-Memory Pipeline

Чтобы убедиться, что буфер работает корректно и не течет, создадим простой тестовый скрипт.

**Файл: `test_audio_pipeline.py`** (в корне проекта)
```python
import asyncio
import websockets
import os

async def simulate_call(duration_sec: int = 5):
    uri = "ws://localhost:8000/ws/copilot?operator_id=op_123&call_id=call_999&auth_token=valid_test"
    
    # Генерируем фиктивные аудио-данные: 320 байт = 20мс @ 16kHz 16-bit mono
    fake_audio_chunk = os.urandom(320) 
    
    try:
        async with websockets.connect(uri) as websocket:
            print(f"Connected. Sending audio for {duration_sec} seconds...")
            
            chunks_per_sec = 50 # 1000ms / 20ms
            total_chunks = duration_sec * chunks_per_sec
            
            for i in range(total_chunks):
                await websocket.send(fake_audio_chunk)
                await asyncio.sleep(0.02) # 20ms
                
            print("Finished sending audio. Closing connection...")
            
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    # Убедитесь, что app.main запущен в другом терминале: poetry run python -m app.main
    asyncio.run(simulate_call(duration_sec=5))
    
    # После выполнения проверьте логи сервера. 
    # Вы должны увидеть: "audio_buffer_created", а затем "audio_buffer_explicitly_removed"
```

---

## Что мы достигли в Подзадаче 1.2:

1. ✅ **Строгое соблюдение 152-ФЗ:** Аудио хранится только в `bytes` внутри `deque` в оперативной памяти. Никаких `tempfile` или записей на диск.
2. ✅ **Защита от OOM (Out of Memory):** 
   - Внутренний механизм `AudioRingBuffer` автоматически удаляет старые чанки, если общая длительность превышает `max_duration_sec` (60 сек по умолчанию).
   - Глобальный `AudioBufferRegistry` имеет фоновую задачу, которая принудительно уничтожает буферы "зомби"-сессий, оборвавшихся без корректного `finally`.
3. ✅ **Async-Safety:** Все операции изменения состояния буфера и реестра защищены `asyncio.Lock`, что предотвращает race conditions при высокой нагрузке.
4. ✅ **Готовность к мониторингу:** Методы `get_stats` предоставляют все необходимые данные для экспорта метрик в Prometheus (размер памяти, количество дропнутых чанков).
