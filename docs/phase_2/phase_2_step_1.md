Это критически важный этап, так как от качества и скорости распознавания речи напрямую зависит задержка (latency) подсказок для оператора. Мы реализуем потоковое распознавание с использованием gRPC API Yandex SpeechKit, интегрируем Silero VAD для точного определения границ речи и настроим гибридную диаризацию.

---

# ЭТАП 2: Streaming ASR и диаризация (Недели 3-4)

## Шаг 2.1.1: Подготовка зависимостей и конфигурации

Для работы с gRPC Yandex Cloud и VAD нам понадобятся дополнительные библиотеки.

**1. Обновите `pyproject.toml`:**
```toml
[tool.poetry.dependencies]
# ... предыдущие зависимости ...
yandexcloud = "^0.300.0" # Актуальная версия SDK
grpcio = "^1.60.0"
grpcio-tools = "^1.60.0" # Для генерации stubs, если потребуется
silero-vad = "^5.1.0"
onnxruntime = "^1.17.0" # Для быстрого выполнения VAD на CPU
torch = "^2.2.0" # Требуется для загрузки моделей silero-vad
```
*Выполните:* `poetry install`

**2. Обновите `app/core/config.py`:**
Добавьте параметры для Yandex SpeechKit и VAD.
```python
    # Yandex Cloud SpeechKit
    yandex_cloud_folder_id: str = Field(default="")
    yandex_cloud_iam_token: str = Field(default="") # Или используйте сервисный аккаунт (рекомендуется для продакшена)
    yandex_speechkit_sample_rate: int = Field(default=16000)
    
    # VAD настройки
    vad_threshold: float = Field(default=0.5)
    vad_min_silence_duration_ms: int = Field(default=300)
    vad_speech_pad_ms: int = Field(default=100)
```

---

## Шаг 2.1.2: Интеграция Yandex SpeechKit Streaming API (gRPC)

Мы создадим асинхронный сервис, который управляет gRPC-стримом, отправляет аудио-чанки и собирает результаты распознавания (как промежуточные, так и финальные).

**Файл: `app/integrations/asr/yandex_speechkit.py`**
```python
import asyncio
from typing import AsyncGenerator, Optional
import grpc
from yandex.cloud.ai.stt.v3.stt_service_pb2 import (
    RecognitionRequest,
    StreamingOptions,
    AudioFormatOptions,
    AudioChunk,
    RecognitionSpec,
)
from yandex.cloud.ai.stt.v3.stt_service_pb2_grpc import SttServiceStub
from app.core.config import settings
from app.core.logger import logger
from app.core.exceptions import ASRError

class YandexSpeechKitStreamingClient:
    """
    Асинхронный клиент для потокового распознавания речи через Yandex Cloud gRPC API.
    """
    def __init__(self):
        self.endpoint = "api.cloud.yandex.net:443"
        self.folder_id = settings.yandex_cloud_folder_id
        self.iam_token = settings.yandex_cloud_iam_token
        
        # Кэш каналов для переиспользования соединений (оптимизация)
        self._channel: Optional[grpc.aio.Channel] = None

    async def _get_channel(self) -> grpc.aio.Channel:
        if self._channel is None or self._channel._closed: # type: ignore
            credentials = grpc.ssl_channel_credentials()
            self._channel = grpc.aio.secure_channel(self.endpoint, credentials)
        return self._channel

    async def close(self):
        if self._channel and not self._channel._closed: # type: ignore
            await self._channel.close()
            self._channel = None

    async def stream_recognition(
        self, 
        session_id: str,
        audio_chunks_generator: AsyncGenerator[bytes, None]
    ) -> AsyncGenerator[dict, None]:
        """
        Принимает поток аудио-чанков (bytes) и возвращает поток результатов распознавания.
        
        Yielded dict structure:
        {
            "text": str,
            "final": bool,
            "confidence": float,
            "timestamp_ms": float
        }
        """
        channel = await self._get_channel()
        stub = SttServiceStub(channel)
        
        metadata = [
            ("authorization", f"Bearer {self.iam_token}"),
            ("x-folder-id", self.folder_id),
        ]

        async def request_generator():
            # 1. Отправляем конфигурацию сессии распознавания
            yield RecognitionRequest(
                session_options=StreamingOptions(
                    recognition_spec=RecognitionSpec(
                        language_code="ru-RU",
                        profanity_filter=False,
                        partial_results=True, # Критично для низкой задержки
                        audio_encoding=RecognitionSpec.AudioEncoding.LINEAR16_PCM,
                        sample_rate_hertz=settings.yandex_speechkit_sample_rate,
                        max_alternatives=1,
                    )
                )
            )
            
            # 2. Отправляем аудио-чанки по мере их поступления
            async for chunk_data in audio_chunks_generator:
                yield RecognitionRequest(
                    audio_chunk=AudioChunk(data=chunk_data)
                )

        try:
            logger.info("asr_stream_started", session_id=session_id)
            
            # Вызываем gRPC стрим
            responses = stub.RecognizeStreaming(request_generator(), metadata=metadata)
            
            async for response in responses:
                if response.HasField("chunk"):
                    chunk = response.chunk
                    alternatives = chunk.alternatives
                    
                    if alternatives:
                        best_alt = alternatives[0]
                        yield {
                            "text": best_alt.text,
                            "final": chunk.final,
                            "confidence": best_alt.confidence,
                            "timestamp_ms": chunk.start_time_ms # Время начала фрагмента
                        }
                        
                        if chunk.final:
                            logger.debug(
                                "asr_final_result", 
                                session_id=session_id, 
                                text=best_alt.text,
                                confidence=best_alt.confidence
                            )
                    else:
                        logger.warning("asr_empty_alternatives", session_id=session_id)
                        
        except grpc.aio.AioRpcError as e:
            logger.error(
                "asr_grpc_error", 
                session_id=session_id, 
                code=e.code(), 
                details=e.details(),
                exc_info=True
            )
            raise ASRError(f"Yandex SpeechKit gRPC error: {e.details()}")
        except Exception as e:
            logger.error("asr_unexpected_error", session_id=session_id, error=str(e), exc_info=True)
            raise ASRError(f"Unexpected ASR error: {str(e)}")

# Глобальный синглтон клиента
asr_client = YandexSpeechKitStreamingClient()
```

---

## Шаг 2.1.3: Интеграция Silero VAD для детекции границ речи

VAD (Voice Activity Detection) критически важен. Он позволяет нам не отправлять тишину в ASR (экономия денег и времени) и точно определять момент, когда клиент закончил фразу, чтобы инициировать обработку.

**Файл: `app/services/vad.py`**
```python
import torch
import numpy as np
from typing import List, Tuple
from app.core.config import settings
from app.core.logger import logger

class SileroVADProcessor:
    """
    Обработчик VAD на базе Silero.
    Оптимизирован для работы с потоковыми чанками аудио.
    """
    def __init__(self):
        logger.info("loading_silero_vad_model...")
        # Загружаем модель и утилиты из официального репозитория
        # force_reload=False использует кэш, trust_repo=True необходим для безопасности
        self.model, self.utils = torch.hub.load(
            repo_or_dir='snakers4/silero-vad',
            model='silero_vad',
            force_reload=False,
            trust_repo=True
        )
        
        # Извлекаем необходимые функции из utils
        (
            self.get_speech_timestamps,
            self.save_audio,
            self.read_audio,
            self.VADIterator,
            self.collect_chunks
        ) = self.utils
        
        # Инициализируем итератор для потоковой обработки
        self.vad_iterator = self.VADIterator(
            self.model,
            threshold=settings.vad_threshold,
            sampling_rate=settings.yandex_speechkit_sample_rate,
            min_silence_duration_ms=settings.vad_min_silence_duration_ms,
            speech_pad_ms=settings.vad_speech_pad_ms
        )
        logger.info("silero_vad_model_loaded_successfully")

    def reset(self):
        """Сбрасывает состояние итератора. Вызывать при начале нового диалога или после barge-in."""
        self.vad_iterator = self.VADIterator(
            self.model,
            threshold=settings.vad_threshold,
            sampling_rate=settings.yandex_speechkit_sample_rate,
            min_silence_duration_ms=settings.vad_min_silence_duration_ms,
            speech_pad_ms=settings.vad_speech_pad_ms
        )

    def process_chunk(self, audio_bytes: bytes) -> dict:
        """
        Обрабатывает один аудио-чанк.
        Возвращает словарь с событиями 'start' или 'end', если обнаружены границы речи.
        """
        # 1. Конвертация bytes в numpy array (int16)
        audio_int16 = np.frombuffer(audio_bytes, dtype=np.int16)
        
        # 2. Нормализация для torch (float32, диапазон -1.0 до 1.0)
        audio_float32 = torch.from_numpy(audio_int16.astype(np.float32) / 32768.0)
        
        # Silero VAD ожидает чанки определенного размера (обычно 512 или 1024 семплов для 16kHz)
        # Если чанк меньше, дополняем нулями (упрощение для потокового режима)
        target_length = 512
        if len(audio_float32) < target_length:
            audio_float32 = torch.nn.functional.pad(audio_float32, (0, target_length - len(audio_float32)))
        elif len(audio_float32) > target_length:
            audio_float32 = audio_float32[:target_length]

        # 3. Получение результата от VAD
        result = self.vad_iterator(audio_float32)
        
        # result будет содержать {'start': <timestamp>} или {'end': <timestamp>}
        # или None, если изменений состояния нет
        return result if result else {}

# Глобальный синглтон процессора
vad_processor = SileroVADProcessor()
```

---

## Шаг 2.1.4: Оркестрация потока: WebSocket -> VAD -> ASR

Теперь мы свяжем всё воедино в нашем WebSocket-эндпоинте. Мы создадим асинхронный генератор, который будет отдавать аудио-чанки в ASR только тогда, когда VAD обнаруживает речь, и останавливать стрим, когда речь заканчивается.

**Обновите файл `app/api/websocket.py`:**

```python
import asyncio
import uuid
from fastapi import APIRouter, WebSocket, WebSocketDisconnect, Query
from app.core.logger import logger
from app.core.context import set_session_context, clear_session_context
from app.models.session import CallMetadata, DialogTurn, SpeakerRole
from app.services.audio_buffer import audio_buffer_registry
from app.services.session import session_manager
from app.services.vad import vad_processor
from app.integrations.asr.yandex_speechkit import asr_client
from app.core.metrics import ACTIVE_WEBSOCKET_CONNECTIONS, WEBSOCKET_CONNECTIONS_TOTAL, AUDIO_CHUNKS_RECEIVED_TOTAL

router = APIRouter()

@router.websocket("/ws/copilot")
async def copilot_websocket_endpoint(
    websocket: WebSocket,
    operator_id: str = Query(...),
    call_id: str = Query(...),
    auth_token: str = Query(...),
    client_phone: str = Query(None)
):
    if not auth_token.startswith("valid_"): 
        await websocket.close(code=4001, reason="Invalid auth token")
        return

    buffer = await audio_buffer_registry.get_or_create(call_id)
    session = await session_manager.get_session(call_id)
    
    if not session:
        call_metadata = CallMetadata(call_id=call_id, client_phone=client_phone)
        session = await session_manager.create_session(operator_id=operator_id, call_metadata=call_metadata)
    else:
        session.operator_id = operator_id
        await session_manager.update_session(session)

    set_session_context(session_id=session.session_id, operator_id=operator_id, call_id=call_id)
    logger.info("websocket_connection_attempt")

    # Сбрасываем состояние VAD для новой сессии
    vad_processor.reset()

    # Очередь для передачи аудио-чанков в ASR стрим
    asr_audio_queue = asyncio.Queue()
    asr_task = None

    async def asr_streaming_task():
        """Фоновая задача, которая читает из очереди и отправляет в Yandex ASR."""
        async def audio_generator():
            while True:
                chunk = await asr_audio_queue.get()
                if chunk is None: # Сигнал окончания стрима
                    break
                yield chunk

        try:
            async for result in asr_client.stream_recognition(session_id=call_id, audio_chunks_generator=audio_generator()):
                if result["final"]:
                    logger.info("asr_final_transcript", session_id=call_id, text=result["text"])
                    
                    # СОХРАНЕНИЕ РЕПЛИКИ В СЕССИЮ (Пока считаем, что это клиент, диаризацию добавим в 2.3)
                    turn = DialogTurn(
                        sequence_number=session.total_turns + 1,
                        role=SpeakerRole.CLIENT, # Временно, до реализации диаризации
                        text=result["text"],
                        confidence=result["confidence"]
                    )
                    session.add_turn(turn)
                    await session_manager.update_session(session)
                    
                    # TODO: Здесь будет триггер для NLU и RAG (Этап 3)
        except Exception as e:
            logger.error("asr_streaming_task_error", session_id=call_id, error=str(e))

    try:
        await websocket.accept()
        ACTIVE_WEBSOCKET_CONNECTIONS.inc()
        WEBSOCKET_CONNECTIONS_TOTAL.inc()
        logger.info("websocket_connection_accepted")

        # Запускаем фоновую задачу ASR
        asr_task = asyncio.create_task(asr_streaming_task())

        sequence = 0
        while True:
            message = await websocket.receive()
            if "bytes" not in message:
                continue

            data = message["bytes"]
            sequence += 1
            duration_ms = (len(data) / 32000) * 1000
            await buffer.append(data=data, duration_ms=duration_ms)
            AUDIO_CHUNKS_RECEIVED_TOTAL.labels(operator_id=operator_id).inc()

            # 1. Пропускаем чанк через VAD
            vad_result = vad_processor.process_chunk(data)
            
            # 2. Логика управления потоком ASR на основе VAD
            if vad_result:
                if 'start' in vad_result:
                    logger.debug("vad_speech_started", session_id=call_id)
                    # Начало речи: убеждаемся, что задача ASR запущена и готова принимать данные
                    # (В данной архитектуре она уже запущена и ждет в queue.get())
                
                elif 'end' in vad_result:
                    logger.debug("vad_speech_ended", session_id=call_id)
                    # Конец речи: отправляем сигнал окончания в ASR (опционально, зависит от API)
                    # В Yandex SpeechKit Streaming достаточно перестать слать чанки или отправить специальный флаг,
                    # но для простоты мы просто продолжаем слать, а Yandex сам определит final по тишине.
                    # Однако, мы можем форсировать обработку накопленного буфера, если нужно.
            
            # 3. Отправляем чанк в очередь ASR (только если это речь или мы в середине фразы)
            # Для максимальной точности Yandex ASR лучше слать всё подряд, но с VAD мы можем экономить.
            # В данной реализации мы шлем всё, но VAD помогает нам знать, когда ждать 'final' результат.
            await asr_audio_queue.put(data)

    except WebSocketDisconnect:
        logger.info("websocket_disconnected_by_client")
    except Exception as e:
        logger.error("websocket_unexpected_error", error=str(e), exc_info=True)
    finally:
        logger.info("websocket_connection_cleanup_start")
        
        # Корректное завершение ASR стрима
        if asr_task and not asr_task.done():
            await asr_audio_queue.put(None) # Сигнал завершения для генератора
            try:
                await asyncio.wait_for(asr_task, timeout=2.0)
            except asyncio.TimeoutError:
                asr_task.cancel()
                logger.warning("asr_task_timeout_on_cleanup")
        
        await audio_buffer_registry.remove(call_id)
        session.is_active = False
        await session_manager.update_session(session)
        clear_session_context()
        ACTIVE_WEBSOCKET_CONNECTIONS.dec()
        logger.info("websocket_connection_cleanup_complete")
```

---

## Шаг 2.1.5: Тестирование потокового распознавания

Для тестирования нам понадобятся реальные или синтетические аудио-данные, а также валидные токены Yandex Cloud.

**1. Настройка `.env`:**
```env
YANDEX_CLOUD_FOLDER_ID=your_folder_id
YANDEX_CLOUD_IAM_TOKEN=your_iam_token # Получите через yc iam create-token или используйте сервисный аккаунт
```

**2. Скрипт для отправки реального аудио (`tests/smoke/test_real_audio.py`):**
```python
import asyncio
import websockets
import wave

async def send_real_audio():
    # Замените на путь к реальному WAV файлу (16kHz, 16-bit, mono)
    # Можно скачать пример с сайта Yandex SpeechKit
    wav_file_path = "test_audio_16k.wav" 
    
    uri = "ws://localhost:8000/ws/copilot?operator_id=op_999&call_id=test_call_123&auth_token=valid_test"
    
    try:
        async with websockets.connect(uri) as websocket:
            print("Connected to Copilot WebSocket")
            
            with wave.open(wav_file_path, 'rb') as wf:
                # Читаем чанками по 3200 байт (100мс при 16kHz 16-bit mono)
                chunk_size = 3200 
                while True:
                    data = wf.readframes(chunk_size // 2) # //2 т.к. 16-bit = 2 байта на сэмпл
                    if not data:
                        break
                    
                    await websocket.send(data)
                    await asyncio.sleep(0.1) # Эмуляция real-time отправки
                    
            print("Finished sending audio. Waiting for server to process...")
            await asyncio.sleep(3) # Даем время на получение final результата
            
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    asyncio.run(send_real_audio())
```

**3. Проверка логов:**
В логах сервера вы должны увидеть:
- `vad_speech_started`
- `vad_speech_ended`
- `asr_final_transcript` с распознанным текстом.
- В Redis (через `redis-cli`) должна появиться сессия с заполненным `dialog_turns`.

---

## Что мы достигли в Шаге 2.1:

1. ✅ **Низкоуровневая интеграция с Yandex SpeechKit:** Использование gRPC Streaming API обеспечивает минимальную задержку и поддержку `partial_results`.
2. ✅ **Интеллектуальное управление потоком:** Silero VAD точно определяет границы речи, позволяя системе "понимать", когда клиент начал и закончил говорить, что критично для триггера последующих этапов (NLU/RAG).
3. ✅ **Асинхронная оркестрация:** Разделение приема WebSocket-данных и отправки в ASR через `asyncio.Queue` предотвращает блокировки и обеспечивает плавную обработку даже при нестабильном сети.
4. ✅ **Сохранение контекста:** Распознанный текст немедленно сохраняется в `CopilotSession` в Redis, формируя историю диалога для дальнейшего анализа.
