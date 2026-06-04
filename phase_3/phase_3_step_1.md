Мы создадим надежный пайплайн индексации, который будет преобразовывать регламенты и скрипты в векторы, готовые к сверхбыстрому поиску.

---

## Шаг 3.1.1: Зависимости и Конфигурация

Для работы с векторной базой и эмбеддингами нам понадобятся специализированные библиотеки.

**1. Обновите `pyproject.toml`:**
```toml
[tool.poetry.dependencies]
# ... предыдущие зависимости ...
qdrant-client = "^1.9.0" # Асинхронный клиент для Qdrant
sentence-transformers = "^3.0.0" # Для генерации эмбеддингов
langchain-text-splitters = "^0.2.0" # Для умного чанкинга документов
tiktoken = "^0.7.0" # Для подсчета токенов при чанкинге
```
*Выполните:* `poetry install`

**2. Обновите `app/core/config.py`:**
```python
    # Qdrant (Vector DB)
    qdrant_url: str = Field(default="http://localhost:6333")
    qdrant_api_key: Optional[str] = Field(default=None)
    qdrant_collection_name: str = Field(default="copilot_knowledge_base")
    
    # RAG & Embeddings
    embedding_model_name: str = Field(default="intfloat/multilingual-e5-large")
    chunk_size_tokens: int = Field(default=512)
    chunk_overlap_tokens: int = Field(default=50)
```
*Примечание:* Модель `intfloat/multilingual-e5-large` выбрана не случайно. На данный момент она является state-of-the-art для мультиязычных (включая русский) задач семантического поиска, значительно превосходя старые `rubert` или `labse` по качеству и скорости.

---

## Шаг 3.1.2: Модели данных для Базы Знаний

Нам нужно строго типизировать то, что мы храним в Qdrant. В Qdrant это называется `Payload`.

**Файл: `app/models/knowledge.py`**
```python
from datetime import datetime
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field

class DocumentType(str, Enum):
    REGULATION = "regulation"
    FAQ = "faq"
    SCRIPT = "script"
    PRODUCT_CARD = "product_card"

class KnowledgeChunkPayload(BaseModel):
    """
    Payload, который сохраняется вместе с вектором в Qdrant.
    Используется для фильтрации и отображения источника в UI.
    """
    document_id: str
    document_title: str
    document_type: DocumentType
    chunk_text: str
    source_url: Optional[str] = None
    last_updated: datetime = Field(default_factory=datetime.utcnow)
    audience: str = Field(default="all") # Например: "all", "vip", "newbies"

    class Config:
        use_enum_values = True
```

---

## Шаг 3.1.3: Сервис Эмбеддингов (С блокировкой Event Loop)

Библиотека `sentence-transformers` по своей природе синхронна и может блокировать асинхронный цикл событий FastAPI при загрузке модели или кодировании больших текстов. Мы решим это с помощью `asyncio.to_thread`.

**Файл: `app/services/embedding.py`**
```python
import asyncio
from typing import List
from sentence_transformers import SentenceTransformer
from app.core.config import settings
from app.core.logger import logger

class EmbeddingService:
    def __init__(self):
        self._model: Optional[SentenceTransformer] = None
        logger.info("embedding_service_initialized_lazy")

    @property
    def model(self) -> SentenceTransformer:
        """Lazy loading модели для экономии памяти при старте, если сервис не используется."""
        if self._model is None:
            logger.info(f"loading_embedding_model: {settings.embedding_model_name}")
            # device="cpu" или "cuda" в зависимости от окружения. 
            # Для production с GPU лучше вынести это в отдельный микросервис или использовать onnx.
            self._model = SentenceTransformer(settings.embedding_model_name, device="cpu")
            logger.info("embedding_model_loaded_successfully")
        return self._model

    async def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """
        Асинхронно генерирует эмбеддинги для списка текстов.
        Использует to_thread, чтобы не блокировать asyncio event loop.
        """
        if not texts:
            return []
            
        def _encode():
            # model.encode возвращает numpy array, конвертируем в list of lists
            embeddings = self.model.encode(
                texts, 
                convert_to_numpy=True, 
                show_progress_bar=False,
                batch_size=32 # Оптимизация для CPU
            )
            return embeddings.tolist()

        # Выполняем тяжелую CPU-операцию в отдельном потоке
        return await asyncio.to_thread(_encode)

# Глобальный синглтон
embedding_service = EmbeddingService()
```

---

## Шаг 3.1.4: Асинхронный клиент Qdrant

Создаем надежную обертку над официальным `AsyncQdrantClient`, которая гарантирует создание коллекции с правильными индексами при первом запуске.

**Файл: `app/integrations/vector_db/qdrant_client.py`**
```python
from typing import List, Optional
from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models
from app.core.config import settings
from app.core.logger import logger
from app.models.knowledge import KnowledgeChunkPayload

class VectorDBService:
    def __init__(self):
        self.client = AsyncQdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key,
            timeout=10.0
        )
        self.collection_name = settings.qdrant_collection_name
        # Размерность вектора для multilingual-e5-large равна 1024
        self.vector_size = 1024 
        logger.info("vector_db_service_initialized")

    async def ensure_collection(self) -> None:
        """Проверяет существование коллекции и создает её с оптимальными настройками, если нужно."""
        try:
            collections = await self.client.get_collections()
            if any(c.name == self.collection_name for c in collections.collections):
                logger.info(f"collection_exists: {self.collection_name}")
                return

            logger.info(f"creating_collection: {self.collection_name}")
            await self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=self.vector_size,
                    distance=models.Distance.COSINE, # Косинусная мера лучше всего для e5-large
                    on_disk=True # Экономия RAM, векторы хранятся на диске, в RAM только индексы
                ),
                optimizers_config=models.OptimizersConfigDiff(
                    indexing_threshold=10000, # Оптимизация для быстрой вставки
                ),
                hnsw_config=models.HnswConfigDiff(
                    m=16,
                    ef_construct=100
                )
            )
            logger.info("collection_created_successfully")
        except Exception as e:
            logger.error("collection_creation_failed", error=str(e))
            raise

    async def upsert_chunks(
        self, 
        payloads: List[KnowledgeChunkPayload], 
        vectors: List[List[float]]
    ) -> None:
        """Вставляет или обновляет чанки в Qdrant."""
        if len(payloads) != len(vectors):
            raise ValueError("Количество payload и векторов должно совпадать")

        points = [
            models.PointStruct(
                id=idx, # В реальном продакшене лучше использовать хэш текста или UUID
                vector=vector,
                payload=p.model_dump()
            )
            for idx, (p, vector) in enumerate(zip(payloads, vectors))
        ]

        await self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True
        )
        logger.info("chunks_upserted", count=len(points))

    async def delete_by_document_id(self, document_id: str) -> None:
        """Удаляет все чанки, связанные с конкретным документом (для обновления)."""
        await self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(value=document_id)
                    )
                ]
            )
        )
        logger.info("document_chunks_deleted", document_id=document_id)

# Глобальный синглтон
vector_db = VectorDBService()
```

---

## Шаг 3.1.5: Скрипт Индексации (Ingestion Pipeline)

Этот скрипт **не является частью FastAPI приложения**. Он запускается отдельно (вручную, по расписанию или в CI/CD пайплайне) для загрузки знаний в базу.

**Файл: `scripts/ingest_kb.py`**
```python
import asyncio
import json
import uuid
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.core.config import settings
from app.core.logger import setup_logger, logger
from app.models.knowledge import KnowledgeChunkPayload, DocumentType
from app.services.embedding import embedding_service
from app.integrations.vector_db.qdrant_client import vector_db

# Пример данных (в реальности это парсинг Confluence/Notion/Word)
MOCK_DOCUMENTS = [
    {
        "id": "doc_001",
        "title": "Регламент возврата средств за СБП",
        "type": "regulation",
        "content": "Если клиент жалуется на ошибку 503 при оплате через СБП, необходимо: 1. Уточнить номер телефона. 2. Проверить статус в биллинге. 3. Если транзакция не прошла, предложить оплату картой. Возврат средств при ошибке 503 осуществляется автоматически в течение 3 рабочих дней.",
        "url": "http://wiki.internal/sbp-refund"
    },
    {
        "id": "doc_002",
        "title": "Скрипт работы с возражением 'Дорого'",
        "type": "script",
        "content": "Клиент: 'У вас слишком дорого'. Оператор: 'Я понимаю ваше желание сэкономить. Однако наш тариф включает круглосуточную поддержку и расширенную гарантию, что в долгосрочной перспективе экономит ваши средства. Могу предложить рассрочку на 3 месяца без переплат.'",
        "url": "http://wiki.internal/objections"
    }
]

async def main():
    setup_logger()
    logger.info("starting_knowledge_base_ingestion")

    # 1. Инициализация БД и модели
    await vector_db.ensure_collection()
    _ = embedding_service.model # Trigger lazy loading

    # 2. Настройка чанкера
    # Используем токенайзер, совместимый с нашей моделью эмбеддингов
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size_tokens,
        chunk_overlap=settings.chunk_overlap_tokens,
        length_function=len # Упрощенно по символам, для продакшена лучше использовать tiktoken
    )

    all_payloads = []
    all_texts = []

    # 3. Обработка документов
    for doc in MOCK_DOCUMENTS:
        logger.info("processing_document", doc_id=doc["id"], title=doc["title"])
        
        # Удаляем старые версии этого документа (идемпотентность обновления)
        await vector_db.delete_by_document_id(doc["id"])

        # Разбиваем на чанки
        chunks = text_splitter.split_text(doc["content"])
        
        for i, chunk_text in enumerate(chunks):
            payload = KnowledgeChunkPayload(
                document_id=doc["id"],
                document_title=doc["title"],
                document_type=DocumentType(doc["type"]),
                chunk_text=chunk_text,
                source_url=doc["url"]
            )
            all_payloads.append(payload)
            all_texts.append(chunk_text)

    # 4. Генерация эмбеддингов батчем
    if all_texts:
        logger.info("generating_embeddings", count=len(all_texts))
        vectors = await embedding_service.embed_texts(all_texts)
        
        # 5. Загрузка в Qdrant
        logger.info("upserting_to_qdrant")
        await vector_db.upsert_chunks(all_payloads, vectors)
        
    logger.info("knowledge_base_ingestion_completed_successfully")

if __name__ == "__main__":
    asyncio.run(main())
```

---

## Шаг 3.1.6: Запуск и Валидация

**1. Запустите Qdrant через Docker:**
```bash
docker run -d -p 6333:6333 -p 6334:6334 \
    -v $(pwd)/qdrant_storage:/qdrant/storage:z \
    qdrant/qdrant:v1.9.0
```

**2. Запустите скрипт индексации:**
```bash
poetry run python scripts/ingest_kb.py
```
*Ожидаемый вывод:* Модель загрузится (это может занять 10-20 секунд при первом запуске), затем вы увидите логи о создании чанков и успешной загрузке в Qdrant.

**3. Проверьте через Qdrant Web UI:**
Откройте браузер и перейдите по адресу: `http://localhost:6333/dashboard`
Вы должны увидеть коллекцию `copilot_knowledge_base`, а внутри неё 2-3 точки (points) с векторами и payload, содержащим текст регламентов.

---

## Что мы достигли в Подзадаче 3.1:

1. ✅ **State-of-the-Art Эмбеддинги:** Использование `multilingual-e5-large` гарантирует высокое качество семантического поиска именно для русского языка.
2. ✅ **Async-Safety:** Интеграция `asyncio.to_thread` для эмбеддингов и использование `AsyncQdrantClient` гарантируют, что процесс индексации (или будущего поиска) не заблокирует основной цикл FastAPI.
3. ✅ **Идемпотентность и Управление жизненным циклом:** Скрипт сначала удаляет старые чанки по `document_id`, а затем загружает новые. Это позволяет безопасно обновлять регламенты без дублирования данных.
4. ✅ **Оптимизация Qdrant:** Настройка `on_disk=True` для векторов и правильные параметры HNSW обеспечивают баланс между скоростью поиска и потреблением оперативной памяти, что критично для production.
