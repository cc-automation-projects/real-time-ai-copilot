# ЭТАП 1, ПОДЗАДАЧА 1.1: Развёртывание FastAPI WebSocket-сервера и фундамент

## Шаг 1.1.1: Инициализация проекта и инструментация

Создадим структуру и настроим инструменты контроля качества кода. Это гарантирует, что любой код, попадающий в репозиторий, соответствует стандартам.

**1. Создание структуры каталогов:**
```bash
mkdir ai_copilot && cd ai_copilot
mkdir -p app/{api,core,models,services,pipeline,utils}
mkdir -p tests/{unit,integration}
touch app/__init__.py app/core/__init__.py app/models/__init__.py
```

**2. Файл `pyproject.toml` (Управление зависимостями):**
Используем Poetry для строгого контроля версий.
```toml
[tool.poetry]
name = "ai_copilot"
version = "0.1.0"
description = "Real-time AI Copilot for Contact Center"
authors = ["Your Team <dev@company.com>"]
package-mode = false

[tool.poetry.dependencies]
python = "^3.12"
fastapi = "^0.115.0"
uvicorn = {extras = ["standard"], version = "^0.32.0"}
websockets = "^13.0"
pydantic = {extras = ["email"], version = "^2.9.0"}
pydantic-settings = "^2.5.0"
structlog = "^24.4.0"
redis = {extras = ["hiredis"], version = "^5.1.0"}
prometheus-client = "^0.21.0"
tenacity = "^9.0.0"

[tool.poetry.group.dev.dependencies]
ruff = "^0.6.0"
mypy = "^1.11.0"
pytest = "^8.3.0"
pytest-asyncio = "^0.24.0"
pre-commit = "^3.8.0"

[tool.ruff]
line-length = 100
target-version = "py312"
select = ["E", "F", "I", "N", "W", "B", "UP", "RUF"]

[tool.mypy]
python_version = "3.12"
strict = true
warn_return_any = true
warn_unused_configs = true
disallow_untyped_defs = true
plugins = ["pydantic.mypy"]

[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]
```

**3. Настройка Pre-commit (` .pre-commit-config.yaml`):**
```yaml
repos:
  - repo: https://github.com/astral-sh/ruff-pre-commit
    rev: v0.6.0
    hooks:
      - id: ruff
        args: [--fix]
      - id: ruff-format
  - repo: https://github.com/pre-commit/mirrors-mypy
    rev: v1.11.0
    hooks:
      - id: mypy
        additional_dependencies: [pydantic]
```
*Действие:* Выполните `poetry install` и `pre-commit install`.

---

## Шаг 1.1.2: Конфигурация и Контекстное Логирование

В асинхронном сервере, обрабатывающем сотни звонков одновременно, критически важно, чтобы каждый лог был привязан к конкретному `session_id`. Мы используем `contextvars` для этого.

**1. Конфигурация (`app/core/config.py`):**
```python
from pydantic import Field, RedisDsn
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    app_env: str = Field(default="development")
    app_host: str = Field(default="0.0.0.0")
    app_port: int = Field(default=8000)
    log_level: str = Field(default="INFO")

    # Redis для сессий
    redis_url: RedisDsn = Field(default="redis://localhost:6379/0")

    # Аудио параметры (будут использованы в 1.2)
    audio_sample_rate: int = Field(default=16000)
    max_audio_buffer_seconds: float = Field(default=60.0)

settings = Settings()
```

**2. Контекстные переменные (`app/core/context.py`):**
```python
from contextvars import ContextVar
from typing import Optional

# Эти переменные будут автоматически подхватываться логгером
session_id_var: ContextVar[Optional[str]] = ContextVar("session_id", default=None)
operator_id_var: ContextVar[Optional[str]] = ContextVar("operator_id", default=None)
call_id_var: ContextVar[Optional[str]] = ContextVar("call_id", default=None)

def set_session_context(session_id: str, operator_id: str, call_id: str) -> None:
    session_id_var.set(session_id)
    operator_id_var.set(operator_id)
    call_id_var.set(call_id)

def clear_session_context() -> None:
    session_id_var.set(None)
    operator_id_var.set(None)
    call_id_var.set(None)
```

**3. Структурированный логгер (`app/core/logger.py`):**
```python
import logging
import sys
from typing import Any
import structlog
from app.core.config import settings
from app.core.context import session_id_var, operator_id_var, call_id_var

def add_context_vars(
    logger: logging.Logger, method_name: str, event_dict: dict[str, Any]
) -> dict[str, Any]:
    """Инжектирует контекст звонка в каждый лог-сообщение."""
    event_dict["session_id"] = session_id_var.get()
    event_dict["operator_id"] = operator_id_var.get()
    event_dict["call_id"] = call_id_var.get()
    event_dict["app"] = "ai_copilot"
    return event_dict

def setup_logger() -> None:
    log_level = getattr(logging, settings.log_level.upper(), logging.INFO)
    
    # Базовая настройка стандартного logging для перехвата логов сторонних библиотек
    logging.basicConfig(
        format="%(message)s", stream=sys.stdout, level=log_level
    )

    shared_processors = [
        structlog.contextvars.merge_contextvars,
        add_context_vars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.UnicodeDecoder(),
    ]

    if settings.app_env == "development":
        processors = shared_processors + [structlog.dev.ConsoleRenderer(colors=True)]
    else:
        processors = shared_processors + [structlog.processors.JSONRenderer()]

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )

logger = structlog.get_logger("copilot")
```

---

## Шаг 1.1.3: Исключения и Модели

**1. Иерархия исключений (`app/core/exceptions.py`):**
```python
class CopilotBaseError(Exception):
    """Базовое исключение для всего приложения."""
    def __init__(self, message: str, details: dict | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}

class WebSocketConnectionError(CopilotBaseError):
    """Ошибка при установке или поддержании WebSocket соединения."""
    pass

class AudioProcessingError(CopilotBaseError):
    """Ошибка обработки аудио-данных."""
    pass
```

**2. Модель аутентификации WebSocket (`app/models/websocket.py`):**
```python
from pydantic import BaseModel, Field

class WSConnectionParams(BaseModel):
    """Параметры, ожидаемые при подключении к WebSocket."""
    operator_id: str = Field(..., description="Уникальный ID оператора")
    call_id: str = Field(..., description="Уникальный ID звонка из АТС")
    auth_token: str = Field(..., description="JWT токен для валидации прав")
    # В будущем можно добавить client_phone, queue_name и т.д.
```

---

## Шаг 1.1.4: Реализация FastAPI WebSocket-сервера

Теперь мы создаем сам сервер. Он должен принимать бинарные данные, валидировать подключение и корректно обрабатывать разрывы связи.

**1. Фабрика приложения (`app/main.py`):**
```python
from contextlib import asynccontextmanager
from typing import AsyncGenerator
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.core.config import settings
from app.core.logger import setup_logger, logger
from app.api.websocket import router as ws_router

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Управление жизненным циклом приложения."""
    setup_logger()
    logger.info("application_starting", host=settings.app_host, port=settings.app_port)
    
    # Здесь позже мы запустим фоновые задачи (очистка буферов)
    
    yield
    
    logger.info("application_shutting_down")
    # Здесь мы корректно закроем все активные WebSocket соединения и буферы

def create_app() -> FastAPI:
    app = FastAPI(
        title="AI Copilot WebSocket Server",
        version="0.1.0",
        lifespan=lifespan,
        docs_url="/docs" if settings.app_env != "production" else None,
    )
    
    # Разрешаем CORS только для фронтенда виджета (в production настроить строго)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if settings.app_env == "development" else [],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    app.include_router(ws_router)
    return app

app = create_app()

if __name__ == "__main__":
    import uvicorn
    # Используем standard uvicorn для поддержки websockets и lifecycle
    uvicorn.run(
        "app.main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=settings.app_env == "development",
        log_level=settings.log_level.lower(),
    )
```

**2. WebSocket Эндпоинт (`app/api/websocket.py`):**
```python
import asyncio
from fastapi import APIRouter, WebSocket, WebSocketDisconnect, Query
from app.core.logger import logger
from app.core.context import set_session_context, clear_session_context
from app.core.exceptions import WebSocketConnectionError
from app.models.websocket import WSConnectionParams
import uuid

router = APIRouter()

@router.websocket("/ws/copilot")
async def copilot_websocket_endpoint(
    websocket: WebSocket,
    operator_id: str = Query(..., description="ID оператора"),
    call_id: str = Query(..., description="ID звонка"),
    auth_token: str = Query(..., description="Токен авторизации")
):
    """
    Основной endpoint для приема потокового аудио от АТС/Softphone.
    Ожидает бинарные данные (PCM 16kHz, 16-bit, mono).
    """
    session_id = str(uuid.uuid4())
    
    # 1. Валидация (заглушка для примера, в реальности - проверка auth_token через Redis/DB)
    if not auth_token.startswith("valid_"): 
        await websocket.close(code=4001, reason="Invalid auth token")
        return

    # 2. Установка контекста для логирования
    set_session_context(session_id=session_id, operator_id=operator_id, call_id=call_id)
    logger.info("websocket_connection_attempt")

    try:
        # 3. Принятие соединения
        await websocket.accept()
        logger.info("websocket_connection_accepted")

        # 4. Основной цикл приема данных
        while True:
            # ВАЖНО: Мы ожидаем именно бинарные данные (bytes), а не текст (JSON)
            # Это критично для производительности и избежания оверхеда на base64 кодирование
            data = await websocket.receive_bytes()
            
            if not data:
                continue

            # 5. Здесь будет вызов AudioRingBuffer из Подзадачи 1.2
            # await audio_buffer_registry.append_chunk(session_id, data)
            
            # Эмуляция эхо-ответа для проверки связи (будет удалено в 1.2)
            # await websocket.send_text(f"Received {len(data)} bytes")

    except WebSocketDisconnect:
        logger.info("websocket_disconnected_by_client")
    except RuntimeError as e:
        # Часто возникает при попытке отправить данные в уже закрытый сокет
        logger.warning("websocket_runtime_error", error=str(e))
    except Exception as e:
        logger.error("websocket_unexpected_error", error=str(e), exc_info=True)
        try:
            await websocket.close(code=1011, reason="Internal server error")
        except Exception:
            pass
    finally:
        # 6. Очистка контекста и ресурсов при завершении
        logger.info("websocket_connection_cleanup")
        clear_session_context()
        # Здесь будет вызов: await audio_buffer_registry.remove(session_id)
```

---

## Проверка и Действия для Шага 1.1

1. Создайте файл `.env` в корне проекта:
   ```env
   APP_ENV=development
   LOG_LEVEL=DEBUG
   REDIS_URL=redis://localhost:6379/0
   ```
2. Запустите приложение:
   ```bash
   poetry run python -m app.main
   ```
3. Протестируйте подключение (можно использовать простой Python-скрипт или Postman, поддерживающий WebSocket):
   ```python
   import asyncio
   import websockets

   async def test_ws():
       uri = "ws://localhost:8000/ws/copilot?operator_id=op_123&call_id=call_999&auth_token=valid_test_token"
       async with websockets.connect(uri) as websocket:
           print("Connected!")
           # Отправляем фиктивные бинарные данные (1024 байта)
           await websocket.send(b'\x00' * 1024)
           response = await websocket.recv()
           print(f"Server says: {response}")

   asyncio.run(test_ws())
   ```
4. Проверьте логи в консоли. Вы должны увидеть JSON-логи (или цветные в dev-режиме), где **каждая строка содержит `session_id`, `operator_id` и `call_id`**. Это доказывает, что контекстное логирование работает.

---

### Что мы достигли в Подзадаче 1.1:
- ✅ Строгая типизация и контроль качества (Ruff, MyPy, Pre-commit).
- ✅ Надежная конфигурация через Pydantic.
- ✅ **Production-grade логирование**, которое автоматически трассирует каждый чанк аудио до конкретного звонка.
- ✅ Высокопроизводительный WebSocket-сервер, принимающий "сырые" бинарные данные без оверхеда на сериализацию.
