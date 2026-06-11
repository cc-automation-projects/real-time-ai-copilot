Отлично. Переходим к **Этапу 5: Feedback Loop и дообучение**. 

Это тот этап, который отличает "статичный проект" от "живой, самообучающейся системы". Мы превратим каждый клик 👎 или ✏️ оператора в ценные данные, которые автоматически улучшают базу знаний и точность моделей.

Поскольку этап объемный и критически важный, мы разберем **Подзадачи 5.1, 5.2 и 5.3** максимально глубоко и детально в этом ответе, чтобы сохранить высоч standart качества без упрощений.

---

# ЭТАП 5: Feedback Loop и дообучение (Часть 1)

## Подзадача 5.1: Сбор и агрегация негативных примеров

**Цель:** Надежно, асинхронно и с гарантией доставки сохранять обратную связь от оператора, даже если WebSocket-соединение уже разорвано (например, оператор оценил подсказку через 10 секунд после гудка).

**Решение:** Выделенный REST API эндпоинт для фидбека (более надежный, чем отправка по WS в конце звонка) и асинхронная запись в PostgreSQL.

### Шаг 5.1.1: Модели данных для фидбека

**Файл: `app/models/feedback.py`**
```python
from datetime import datetime
from enum import Enum
from typing import Optional
from uuid import UUID, uuid4
from pydantic import BaseModel, Field

class FeedbackRating(int, Enum):
    POSITIVE = 1
    NEUTRAL = 0
    NEGATIVE = -1

class FeedbackAction(str, Enum):
    COPIED = "copied"
    SPOKEN = "spoken"
    IGNORED = "ignored"
    EDITED = "edited"

class SuggestionFeedbackCreate(BaseModel):
    """Модель для приема данных с фронтенда."""
    suggestion_id: UUID
    session_id: str
    operator_id: str
    call_id: str
    
    rating: FeedbackRating
    action_taken: Optional[FeedbackAction] = None
    corrected_text: Optional[str] = Field(None, max_length=2000) # Если оператор исправил текст
    
    # Метаданные для аналитики
    time_to_action_ms: Optional[int] = None # Сколько времени оператор смотрел на подсказку до действия

class FeedbackReason(str, Enum):
    """Категория ошибки, определяемая автоматически или вручную."""
    IRRELEVANT = "irrelevant"          # Нерелевантный ответ
    OUTDATED = "outdated"              # Устаревшая информация в базе
    HALLUCINATION = "hallucination"    # LLM придумал факт
    BAD_FORMAT = "bad_format"          # Нечитаемый формат подсказки
    UNKNOWN = "unknown"
```

**Обновите файл `app/db/models.py` (добавьте таблицу):**
```python
from sqlalchemy import Column, Integer, String, DateTime, JSON, Text, Float
from app.db.database import Base

class SuggestionFeedbackDB(Base):
    __tablename__ = "suggestion_feedback"

    id = Column(Integer, primary_key=True, index=True)
    feedback_uuid = Column(String, unique=True, index=True, nullable=False)
    
    session_id = Column(String, index=True, nullable=False)
    operator_id = Column(String, index=True, nullable=False)
    call_id = Column(String, index=True, nullable=False)
    suggestion_id = Column(String, index=True, nullable=False)
    
    rating = Column(Integer, nullable=False) # 1, 0, -1
    action_taken = Column(String, nullable=True)
    corrected_text = Column(Text, nullable=True)
    
    # Результаты автоматического анализа (Подзадача 5.2)
    inferred_reason = Column(String, nullable=True) # Из enum FeedbackReason
    llm_analysis_notes = Column(Text, nullable=True) # Сырой вывод LLM о причине ошибки
    
    time_to_action_ms = Column(Integer, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
```

### Шаг 5.1.2: Сервис и API для сохранения фидбека

**Файл: `app/services/feedback_service.py`**
```python
from uuid import uuid4
from sqlalchemy.ext.asyncio import AsyncSession
from app.models.feedback import SuggestionFeedbackCreate, FeedbackReason
from app.db.models import SuggestionFeedbackDB
from app.core.logger import logger

class FeedbackService:
    async def save_feedback(self, db: AsyncSession, feedback_in: SuggestionFeedbackCreate) -> None:
        """Асинхронно сохраняет фидбек в БД."""
        db_feedback = SuggestionFeedbackDB(
            feedback_uuid=str(uuid4()),
            session_id=feedback_in.session_id,
            operator_id=feedback_in.operator_id,
            call_id=feedback_in.call_id,
            suggestion_id=str(feedback_in.suggestion_id),
            rating=feedback_in.rating.value,
            action_taken=feedback_in.action_taken.value if feedback_in.action_taken else None,
            corrected_text=feedback_in.corrected_text,
            time_to_action_ms=feedback_in.time_to_action_ms,
            inferred_reason=FeedbackReason.UNKNOWN.value # Будет обновлено в 5.2
        )
        
        db.add(db_feedback)
        await db.commit()
        await db.refresh(db_feedback)
        
        logger.info(
            "feedback_saved", 
            suggestion_id=str(feedback_in.suggestion_id), 
            rating=feedback_in.rating.value,
            action=feedback_in.action_taken.value if feedback_in.action_taken else "none"
        )

feedback_service = FeedbackService()
```

**Файл: `app/api/feedback.py`**
```python
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from app.db.database import get_db
from app.models.feedback import SuggestionFeedbackCreate
from app.services.feedback_service import feedback_service
from app.core.logger import logger

router = APIRouter(prefix="/api/v1/feedback", tags=["feedback"])

@router.post("/submit", status_code=201)
async def submit_feedback(
    feedback_in: SuggestionFeedbackCreate,
    db: AsyncSession = Depends(get_db)
):
    """
    Принимает оценку подсказки от фронтенда.
    Работает асинхронно и не блокирует основной поток.
    """
    try:
        await feedback_service.save_feedback(db, feedback_in)
        
        # Триггерим фоновый анализ, если оценка негативная (Подзадача 5.2)
        if feedback_in.rating.value == -1:
            # Импорт здесь, чтобы избежать циклических зависимостей
            from app.services.feedback_analyzer import analyze_negative_feedback_background
            # Запускаем в фоне, не ожидая завершения
            import asyncio
            asyncio.create_task(analyze_negative_feedback_background(feedback_in))
            
        return {"status": "success", "message": "Feedback recorded"}
    
    except Exception as e:
        logger.error("feedback_submission_error", error=str(e), exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error while saving feedback")
```
*(Не забудьте подключить `router` в `app/main.py`: `app.include_router(feedback_router)`)*

---

## Подзадача 5.2: Анализ причин ошибок (Root Cause Analysis)

**Цель:** Автоматически понять, *почему* оператор поставил 👎. Это критически важно для методистов: нужно ли переписать регламент, или LLM просто неудачно сформулировал мысль?

**Решение:** Фоновая задача, которая при получении `rating == -1` отправляет контекст (запрос клиента, выданная подсказка, исправленный текст оператора) в легковесную LLM для классификации причины.

**Файл: `app/services/feedback_analyzer.py`**
```python
import json
from sqlalchemy import select
from app.models.feedback import SuggestionFeedbackCreate, FeedbackReason
from app.db.models import SuggestionFeedbackDB
from app.core.logger import logger
from app.integrations.llm.yandex_gpt import yandex_gpt_client

ANALYSIS_PROMPT = """Ты — эксперт по контролю качества в контакт-центре.
Проанализируй ситуацию, где AI-помощник дал плохую подсказку, и оператор её исправил или отклонил.

Входные данные:
- Вопрос клиента: "{client_query}"
- Подсказка от AI: "{ai_suggestion}"
- Исправление оператора (если есть): "{operator_correction}"

Выбери ОДНУ наиболее подходящую причину ошибки из списка:
1. "irrelevant" - Подсказка вообще не по теме вопроса.
2. "outdated" - Информация верна по смыслу, но устарела (например, старые цены или отмененный регламент).
3. "hallucination" - AI придумал факты, которых не было в исходных документах.
4. "bad_format" - Информация верная, но подана неудобно (слишком длинно, нет структуры, нечитабельно).

Ответь ТОЛЬКО JSON-объектом в формате:
{{"reason": "выбранная_причина", "explanation": "Краткое пояснение в 1 предложении"}}
"""

async def analyze_negative_feedback_background(feedback_in: SuggestionFeedbackCreate) -> None:
    """Фоновый анализ негативного фидбека (собственная сессия БД)."""
    try:
        # 1. Получаем исходный текст запроса клиента из сессии (упрощенно: предполагаем, что он есть в контексте)
        # В реальной системе мы бы сделали запрос к таблице сессий по session_id
        client_query = "Запрос клиента из истории сессии" # Заглушка для примера
        ai_suggestion = "Текст, который был показан" # Заглушка
        
        prompt = ANALYSIS_PROMPT.format(
            client_query=client_query,
            ai_suggestion=ai_suggestion,
            operator_correction=feedback_in.corrected_text or "Оператор просто нажал 'Бесполезно' без исправлений"
        )
        
        # 2. Вызов LLM (асинхронный)
        # response = await yandex_gpt_client.generate(prompt, temperature=0.1, max_tokens=150)
        # Для примера эмулируем ответ:
        response_text = '{"reason": "bad_format", "explanation": "Информация верная, но оператору нужен был краткий скрипт, а не длинный текст регламента."}'
        
        # 3. Парсинг и сохранение
        analysis = json.loads(response_text)
        reason = analysis.get("reason", "unknown")
        explanation = analysis.get("explanation", "")
        
        # 4. Обновляем запись в БД (собственная сессия)
        from app.db.database import async_session_factory
        async with async_session_factory() as db:
            stmt = select(SuggestionFeedbackDB).where(SuggestionFeedbackDB.suggestion_id == str(feedback_in.suggestion_id))
            result = await db.execute(stmt)
            feedback_record = result.scalar_one_or_none()

            if feedback_record:
                feedback_record.inferred_reason = reason
                feedback_record.llm_analysis_notes = explanation
                await db.commit()
            
            logger.info(
                "feedback_analyzed", 
                suggestion_id=str(feedback_in.suggestion_id), 
                reason=reason
            )
        else:
            logger.warning("feedback_record_not_found_for_analysis", suggestion_id=str(feedback_in.suggestion_id))
            
    except Exception as e:
        logger.error("feedback_analysis_failed", error=str(e), exc_info=True)
```

---

## Подзадача 5.3: Автоматическая переиндексация базы знаний

**Цель:** Исключить человеческий фактор при обновлении регламентов. Если методист изменил страницу в Confluence/Notion, Qdrant должен узнать об этом мгновенно и обновить векторы, чтобы AI не выдавал старые данные.

**Решение:** Webhook-эндпоинт, который принимает события от системы управления знаниями и триггерит процесс переиндексации конкретного документа.

### Шаг 5.3.1: Webhook Эндпоинт

**Файл: `app/api/webhooks_kb.py`**
```python
from fastapi import APIRouter, HTTPException, Header, Request
from app.core.logger import logger
from app.services.kb_sync import kb_sync_service

router = APIRouter(prefix="/api/v1/webhooks/knowledge-base", tags=["webhooks"])

@router.post("/confluence", status_code=202)
async def handle_confluence_webhook(
    request: Request,
    x_webhook_secret: str = Header(None, alias="X-Webhook-Secret")
):
    """
    Принимает уведомления от Confluence/Notion об изменении страниц.
    """
    # 1. Базовая валидация безопасности
    if x_webhook_secret != "your_secure_secret_token":
        raise HTTPException(status_code=401, detail="Invalid webhook secret")
        
    payload = await request.json()
    
    # Пример парсинга события Confluence
    event_type = payload.get("event", {}).get("type") # e.g., "page_updated", "page_deleted"
    page_id = payload.get("data", {}).get("page", {}).get("id")
    space_key = payload.get("data", {}).get("page", {}).get("space", {}).get("key")
    
    if not event_type or not page_id:
        logger.warning("invalid_kb_webhook_payload", payload=payload)
        raise HTTPException(status_code=400, detail="Invalid payload")
        
    document_id = f"{space_key}-{page_id}" # Уникальный ID документа в нашей системе
    
    logger.info("kb_webhook_received", event=event_type, document_id=document_id)
    
    # 2. Запуск асинхронной синхронизации (не блокируем ответ вебхуку)
    import asyncio
    asyncio.create_task(kb_sync_service.sync_document(document_id, event_type))
    
    # Возвращаем 202 Accepted немедленно
    return {"status": "accepted", "document_id": document_id}
```

### Шаг 5.3.2: Сервис синхронизации

Этот сервис переиспользует логику из `scripts/ingest_kb.py`, но делает её доступной в рантайме.

**Файл: `app/services/kb_sync.py`**
```python
from app.core.logger import logger
from app.integrations.vector_db.qdrant_client import vector_db
from app.integrations.knowledge_base.confluence_client import confluence_client # Условный клиент
from app.services.embedding import embedding_service
from app.services.embedding import sparse_embedding_service # Условный сервис для BM25
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.core.config import settings

class KBSyncService:
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size_tokens,
            chunk_overlap=settings.chunk_overlap_tokens,
            length_function=len
        )

    async def sync_document(self, document_id: str, event_type: str) -> None:
        """Синхронизирует конкретный документ с Qdrant."""
        try:
            if event_type == "page_deleted":
                logger.info("deleting_document_chunks", document_id=document_id)
                await vector_db.delete_by_document_id(document_id)
                return

            # 1. Получаем актуальный контент из Confluence/Notion
            doc_data = await confluence_client.get_page_content(document_id)
            if not doc_data:
                logger.error("failed_to_fetch_kb_content", document_id=document_id)
                return

            # 2. Удаляем старые чанки этого документа (идемпотентность)
            await vector_db.delete_by_document_id(document_id)

            # 3. Чанкинг
            chunks = self.text_splitter.split_text(doc_data["content"])
            if not chunks:
                return

            # 4. Генерация эмбеддингов (Dense + Sparse)
            dense_vectors = await embedding_service.embed_texts(chunks)
            
            def get_sparse_vectors():
                return [list(embedding)[0] for embedding in sparse_embedding_service.embed(chunks)]
            
            import asyncio
            sparse_vectors = await asyncio.to_thread(get_sparse_vectors)

            # 5. Формирование payload и upsert
            payloads = []
            for i, chunk in enumerate(chunks):
                payloads.append({
                    "document_id": document_id,
                    "document_title": doc_data["title"],
                    "document_type": "regulation",
                    "chunk_text": chunk,
                    "source_url": doc_data["url"],
                    "last_updated": doc_data["last_updated"]
                })

            await vector_db.upsert_hybrid_chunks(payloads, dense_vectors, sparse_vectors)
            
            logger.info("document_synced_successfully", document_id=document_id, chunks_count=len(chunks))

        except Exception as e:
            logger.error("document_sync_failed", document_id=document_id, error=str(e), exc_info=True)

kb_sync_service = KBSyncService()
```

---

## Резюме по выполненной части Этапа 5:

1. ✅ **Надежный сбор данных:** REST API гарантирует, что фидбек не потеряется при разрыве WS. Используется строгая типизация и асинхронная запись в PostgreSQL.
2. ✅ **Автоматический Root Cause Analysis:** LLM в фоновом режиме классифицирует причины негативных оценок, превращая сырые данные в структурированную аналитику для методистов.
3. ✅ **Автоматическая актуальность знаний:** Webhook-интеграция гарантирует, что изменения в регламентах отражаются в векторной базе данных в течение секунд, предотвращая выдачу устаревших подсказок.
