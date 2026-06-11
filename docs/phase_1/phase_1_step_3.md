Это "мозг" нашего приложения в моменте. Здесь мы должны гарантировать, что контекст диалога, данные из CRM и история подсказок сохраняются надежно, быстро и не разрастаются до бесконечности (что привело бы к переполнению Redis). Мы будем использовать стратегию **скользящего окна (sliding window)** для списков.

---

## Шаг 1.3.1: Строго типизированные модели сессии

Мы выносим бизнес-логику управления размерами списков прямо в методы моделей Pydantic. Это гарантирует, что где бы мы ни обновляли сессию, она всегда останется валидной и компактной.

**Файл: `app/models/session.py`**
```python
from datetime import datetime
from enum import Enum
from typing import Any, Optional
from uuid import uuid4
from pydantic import BaseModel, Field, ConfigDict

class SpeakerRole(str, Enum):
    CLIENT = "client"
    OPERATOR = "operator"
    SYSTEM = "system"

class CallMetadata(BaseModel):
    """Метаданные звонка, полученные от АТС."""
    call_id: str
    queue_name: Optional[str] = None
    client_phone: Optional[str] = None
    started_at: datetime = Field(default_factory=datetime.utcnow)

class BitrixContext(BaseModel):
    """Кэшированный контекст из CRM для текущего звонка."""
    contact_id: Optional[str] = None
    contact_name: Optional[str] = None
    deal_id: Optional[str] = None
    deal_title: Optional[str] = None
    product_name: Optional[str] = None
    client_segment: Optional[str] = None  # например, "vip", "standard"
    
    model_config = ConfigDict(use_enum_values=True)

class DialogTurn(BaseModel):
    """
    Одна реплика в диалоге.
    Хранится в Redis, поэтому должна быть максимально компактной.
    """
    sequence_number: int
    role: SpeakerRole
    text: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    
    # Результаты NLU (заполняются позже в пайплайне)
    intent: Optional[str] = None
    entities: dict[str, Any] = Field(default_factory=dict)
    confidence: float = 1.0

class CopilotSession(BaseModel):
    """
    Основное состояние сессии оператора.
    Хранится в Redis с TTL.
    """
    session_id: str = Field(default_factory=lambda: str(uuid4()))
    operator_id: str
    created_at: datetime = Field(default_factory=datetime.utcnow)
    last_activity_at: datetime = Field(default_factory=datetime.utcnow)
    
    is_active: bool = True
    
    # Контекст
    call_metadata: Optional[CallMetadata] = None
    bitrix_context: Optional[BitrixContext] = None
    
    # Скользящие окна данных
    # Ограничиваем размер, чтобы не раздувать Redis
    dialog_turns: list[DialogTurn] = Field(default_factory=list, max_length=20)
    suggestions_history: list[str] = Field(default_factory=list, max_length=50) # Храним только ID подсказок
    
    # Статистика
    total_turns: int = 0
    suggestions_shown: int = 0

    model_config = ConfigDict(use_enum_values=True)

    def add_turn(self, turn: DialogTurn) -> None:
        """Добавляет реплику, обеспечивая ограничение размера списка (sliding window)."""
        self.dialog_turns.append(turn)
        self.total_turns += 1
        self.last_activity_at = datetime.utcnow()
        
        # Принудительно обрезаем список, если он превысил лимит Pydantic
        if len(self.dialog_turns) > 20:
            self.dialog_turns = self.dialog_turns[-20:]

    def add_suggestion_id(self, suggestion_id: str) -> None:
        """Добавляет ID показанной подсказки в историю."""
        self.suggestions_history.append(suggestion_id)
        self.suggestions_shown += 1
        self.last_activity_at = datetime.utcnow()
        
        if len(self.suggestions_history) > 50:
            self.suggestions_history = self.suggestions_history[-50:]

    def get_recent_client_turns(self, n: int = 3) -> list[DialogTurn]:
        """Возвращает последние N реплик клиента для контекста RAG."""
        return [t for t in self.dialog_turns if t.role == SpeakerRole.CLIENT][-n:]
```

---

## Шаг 1.3.2: Асинхронный менеджер сессий (Redis)

Мы используем `redis.asyncio`. Для надежности при сохранении мы будем использовать атомарную операцию обновления TTL вместе с данными.

**Файл: `app/services/session.py`**
```python
import redis.asyncio as redis
from typing import Optional
from app.core.config import settings
from app.core.logger import logger
from app.models.session import CopilotSession, CallMetadata, BitrixContext

class SessionManager:
    def __init__(self):
        # decode_responses=True критически важен для автоматического преобразования байтов Redis в строки Python
        self.redis = redis.from_url(
            str(settings.redis_url),
            decode_responses=True,
            socket_timeout=2.0,
            socket_connect_timeout=2.0,
            retry_on_timeout=True,
        )
        # TTL сессии: максимальная длительность звонка + запас на аудит (например, 2 часа)
        self.ttl_seconds = 7200 
        self.key_prefix = "copilot:session:"
        logger.info("session_manager_initialized")

    async def create_session(
        self, 
        operator_id: str, 
        call_metadata: CallMetadata
    ) -> CopilotSession:
        """Создает новую сессию и сохраняет в Redis."""
        session = CopilotSession(
            operator_id=operator_id,
            call_metadata=call_metadata
        )
        await self._save(session)
        logger.info("session_created", session_id=session.session_id, operator_id=operator_id)
        return session

    async def get_session(self, session_id: str) -> Optional[CopilotSession]:
        """Получает сессию. Если найдена, автоматически продлевает TTL."""
        key = f"{self.key_prefix}{session_id}"
        try:
            data = await self.redis.get(key)
            if not data:
                logger.warning("session_not_found", session_id=session_id)
                return None
            
            session = CopilotSession.model_validate_json(data)
            
            # Продлеваем время жизни при каждом обращении (sliding expiration)
            await self.redis.expire(key, self.ttl_seconds)
            return session
        except redis.RedisError as e:
            logger.error("redis_get_error", session_id=session_id, error=str(e))
            return None
        except Exception as e:
            logger.error("session_parse_error", session_id=session_id, error=str(e))
            return None

    async def update_session(self, session: CopilotSession) -> None:
        """Атомарно обновляет состояние сессии в Redis."""
        session.last_activity_at = session.last_activity_at # Обновляется методами модели
        await self._save(session)

    async def _save(self, session: CopilotSession) -> None:
        """Внутренний метод сохранения с установкой TTL."""
        key = f"{self.key_prefix}{session.session_id}"
        try:
            # model_dump_json быстрее и безопаснее, чем json.dumps
            await self.redis.setex(
                key,
                self.ttl_seconds,
                session.model_dump_json()
            )
        except redis.RedisError as e:
            logger.error("redis_save_error", session_id=session.session_id, error=str(e))
            raise

    async def update_bitrix_context(
        self, 
        session_id: str, 
        context: BitrixContext
    ) -> Optional[CopilotSession]:
        """Удобный метод для обогащения сессии данными из CRM."""
        session = await self.get_session(session_id)
        if session:
            session.bitrix_context = context
            await self.update_session(session)
        return session

    async def delete_session(self, session_id: str) -> None:
        """Явно удаляет сессию при завершении звонка."""
        key = f"{self.key_prefix}{session_id}"
        try:
            # Помечаем как неактивную перед удалением (для аудита, если нужно)
            session = await self.get_session(session_id)
            if session:
                session.is_active = False
                await self._save(session)
            
            await self.redis.delete(key)
            logger.info("session_deleted", session_id=session_id)
        except redis.RedisError as e:
            logger.error("redis_delete_error", session_id=session_id, error=str(e))

# Глобальный синглтон
session_manager = SessionManager()
```

---

## Шаг 1.3.3: Интеграция с WebSocket жизненным циклом

Теперь мы свяжем создание и удаление сессии с событиями подключения и отключения клиента в нашем `websocket.py`.

**Обновите файл `app/api/websocket.py`:**

```python
import asyncio
import uuid
from fastapi import APIRouter, WebSocket, WebSocketDisconnect, Query
from app.core.logger import logger
from app.core.context import set_session_context, clear_session_context
from app.models.session import CallMetadata
from app.services.audio_buffer import audio_buffer_registry
from app.services.session import session_manager # <--- НОВЫЙ ИМПОРТ

router = APIRouter()

@router.websocket("/ws/copilot")
async def copilot_websocket_endpoint(
    websocket: WebSocket,
    operator_id: str = Query(..., description="ID оператора"),
    call_id: str = Query(..., description="ID звонка"),
    auth_token: str = Query(..., description="Токен авторизации"),
    client_phone: str = Query(None, description="Номер клиента (опционально)")
):
    session_id = str(uuid.uuid4())
    
    if not auth_token.startswith("valid_"): 
        await websocket.close(code=4001, reason="Invalid auth token")
        return

    set_session_context(session_id=session_id, operator_id=operator_id, call_id=call_id)
    logger.info("websocket_connection_attempt")

    # 1. Инициализация Audio Buffer (из 1.2)
    buffer = await audio_buffer_registry.get_or_create(session_id)

    # 2. Создание сессии в Redis (НОВОЕ)
    call_metadata = CallMetadata(
        call_id=call_id,
        client_phone=client_phone
    )
    session = await session_manager.create_session(
        operator_id=operator_id,
        call_metadata=call_metadata
    )
    # Переопределяем session_id на тот, что сгенерировал менеджер, для консистентности
    session_id = session.session_id 
    set_session_context(session_id=session_id, operator_id=operator_id, call_id=call_id)

    try:
        await websocket.accept()
        logger.info("websocket_connection_accepted", session_id=session_id)

        sequence = 0
        while True:
            data = await websocket.receive_bytes()
            if not data:
                continue

            sequence += 1
            duration_ms = (len(data) / 32000) * 1000
            
            # Добавляем в буфер
            await buffer.append(data=data, duration_ms=duration_ms)
            
            # TODO: Здесь в Этапе 2 мы добавим триггер VAD -> ASR -> update_session

    except WebSocketDisconnect:
        logger.info("websocket_disconnected_by_client", session_id=session_id)
    except Exception as e:
        logger.error("websocket_unexpected_error", session_id=session_id, error=str(e), exc_info=True)
        try:
            await websocket.close(code=1011, reason="Internal server error")
        except Exception:
            pass
    finally:
        # 3. Гарантированная очистка ресурсов (НОВОЕ)
        logger.info("websocket_connection_cleanup_start", session_id=session_id)
        
        # Удаляем аудио-буфер из RAM
        await audio_buffer_registry.remove(session_id)
        
        # Удаляем сессию из Redis (или помечаем неактивной)
        await session_manager.delete_session(session_id)
        
        clear_session_context()
        logger.info("websocket_connection_cleanup_complete", session_id=session_id)
```

---

## Шаг 1.3.4: Тестирование управления сессией

Чтобы убедиться, что Redis работает корректно, нам нужно запустить Redis и проверить, что сессия создается и удаляется.

**1. Запуск Redis (если еще не запущен):**
```bash
docker run -d --name redis-copilot -p 6379:6379 redis:7-alpine redis-server --appendonly yes
```
*(Флаг `--appendonly yes` включает AOF persistence, как требуется в ТЗ для надежности).*

**2. Обновите `.env`:**
Убедитесь, что `REDIS_URL=redis://localhost:6379/0`

**3. Скрипт для проверки (`tests/smoke/test_session.py`):**
```python
import asyncio
import websockets
import json

async def test_session_lifecycle():
    uri = "ws://localhost:8000/ws/copilot?operator_id=op_999&call_id=call_ABC&auth_token=valid_test&client_phone=+79001234567"
    
    print("1. Подключение к WebSocket...")
    async with websockets.connect(uri) as websocket:
        print("   Успешно подключено. Сессия должна быть создана в Redis.")
        
        # Эмулируем отправку аудио
        await websocket.send(b'\x00' * 320)
        print("   Аудио-чанк отправлен.")
        
        # Даем время на обработку
        await asyncio.sleep(1)
        
    print("2. Соединение закрыто. Сессия должна быть удалена из Redis.")
    
    # Проверка через redis-cli (опционально, можно выполнить в терминале):
    # docker exec -it redis-copilot redis-cli KEYS "copilot:session:*"

if __name__ == "__main__":
    asyncio.run(test_session_lifecycle())
```

Запустите сервер (`poetry run python -m app.main`) и затем этот тестовый скрипт. В логах сервера вы должны увидеть четкую последовательность:
1. `session_created`
2. `websocket_connection_accepted`
3. `websocket_disconnected_by_client`
4. `session_deleted`

---

## Что мы достигли в Подзадаче 1.3:

1. ✅ **Строгая типизация:** Все данные сессии описаны через Pydantic V2, что дает автодополнение в IDE и валидацию "на лету".
2. ✅ **Защита от разрастания (Sliding Window):** Методы `add_turn` и `add_suggestion_id` гарантируют, что списки в Redis никогда не превысят 20 и 50 элементов соответственно, экономя память и сетевой трафик.
3. ✅ **Атомарность и надежность:** Использование `setex` гарантирует, что данные и их время жизни (TTL) обновляются за одну атомарную операцию Redis.
4. ✅ **Жизненный цикл:** Сессия создается при подключении и гарантированно очищается в блоке `finally` при любом сценарии отключения (штатном или из-за ошибки).
