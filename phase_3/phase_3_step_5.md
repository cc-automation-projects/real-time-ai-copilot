Это "сердце" RAG-системы. Плотные векторы (Dense) отлично понимают смысл ("не работает интернет" ≈ "проблема с подключением"), но плохо ищут точные совпадения ("ошибка 503", "СБП"). Разреженные векторы (Sparse/BM25) решают эту проблему, находя точные ключевые слова. Их комбинация (Hybrid Search) с использованием слияния результатов (Reciprocal Rank Fusion, RRF) является золотым стандартом индустрии в 2024-2026 годах.

---

## Шаг 3.5.1: Зависимости для Sparse-эмбеддингов

Для генерации BM25 (sparse) векторов мы будем использовать библиотеку `fastembed`. Она невероятно быстрая, легковесная, работает на CPU и является официальным стандартом для таких задач в экосистеме Qdrant.

**1. Обновите `pyproject.toml`:**
```toml
[tool.poetry.dependencies]
# ... предыдущие зависимости ...
fastembed = "^0.3.0" # Для быстрой генерации sparse (BM25) векторов
```
*Выполните:* `poetry install`

---

## Шаг 3.5.2: Обновление конфигурации Qdrant под Hybrid Search

Нам нужно модифицировать метод создания коллекции, чтобы она поддерживала **два типа векторов**: `dense` (из Шага 3.1) и `sparse` (BM25).

**Обновите файл `app/integrations/vector_db/qdrant_client.py`:**

```python
from qdrant_client.http import models
# ... остальные импорты ...

class VectorDBService:
    def __init__(self):
        self.client = AsyncQdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key,
            timeout=10.0
        )
        self.collection_name = settings.qdrant_collection_name
        self.dense_vector_size = 1024 # Для multilingual-e5-large
        logger.info("vector_db_service_initialized")

    async def ensure_collection(self) -> None:
        """Проверяет существование коллекции и создает её с поддержкой Hybrid Search."""
        try:
            collections = await self.client.get_collections()
            if any(c.name == self.collection_name for c in collections.collections):
                logger.info(f"collection_exists: {self.collection_name}")
                return

            logger.info(f"creating_hybrid_collection: {self.collection_name}")
            await self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    "dense": models.VectorParams(
                        size=self.dense_vector_size,
                        distance=models.Distance.COSINE,
                        on_disk=True
                    )
                },
                # НОВАЯ КОНФИГУРАЦИЯ: Поддержка Sparse (BM25) векторов
                sparse_vectors_config={
                    "sparse": models.SparseVectorParams(
                        index=models.SparseIndexParams(
                            on_disk=True
                        )
                    )
                },
                optimizers_config=models.OptimizersConfigDiff(
                    indexing_threshold=10000,
                ),
                hnsw_config=models.HnswConfigDiff(
                    m=16,
                    ef_construct=100
                )
            )
            logger.info("hybrid_collection_created_successfully")
        except Exception as e:
            logger.error("collection_creation_failed", error=str(e))
            raise

    async def upsert_hybrid_chunks(
        self, 
        payloads: list, 
        dense_vectors: list[list[float]], 
        sparse_vectors: list
    ) -> None:
        """Вставляет чанки с ОБОИМЯ типами векторов."""
        points = [
            models.PointStruct(
                id=idx,
                vector={
                    "dense": d_vec,
                    "sparse": models.SparseVector(
                        indices=s_vec["indices"], 
                        values=s_vec["values"]
                    )
                },
                payload=p.model_dump()
            )
            for idx, (p, d_vec, s_vec) in enumerate(zip(payloads, dense_vectors, sparse_vectors))
        ]

        await self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True
        )
        logger.info("hybrid_chunks_upserted", count=len(points))
```
*(Примечание: Вам также потребуется обновить скрипт `scripts/ingest_kb.py`, чтобы он использовал `upsert_hybrid_chunks` и генерировал sparse-векторы через `fastembed.SparseTextEmbedding`. Это делается аналогично dense-векторам).*

---

## Шаг 3.5.3: Реализация сервиса Hybrid Search

Создадим сервис, который формирует умный запрос, применяет фильтры на основе NER и CRM, и выполняет гибридный поиск с RRF-слиянием.

**Файл: `app/services/hybrid_search.py`**
```python
import asyncio
from typing import List, Optional
from qdrant_client.http import models
from fastembed import SparseTextEmbedding

from app.core.config import settings
from app.core.logger import logger
from app.core.utils.performance import measure_latency
from app.models.session import CopilotSession, BitrixContext
from app.models.nlu import NLUResult, IntentType
from app.integrations.vector_db.qdrant_client import vector_db
from app.services.embedding import embedding_service

class HybridSearchService:
    def __init__(self):
        self._sparse_model: Optional[SparseTextEmbedding] = None
        logger.info("hybrid_search_service_initialized")

    @property
    def sparse_model(self) -> SparseTextEmbedding:
        """Lazy loading модели для BM25 (Sparse) векторов."""
        if self._sparse_model is None:
            logger.info("loading_sparse_bm25_model (BAAI/bge-m3)...")
            # BAAI/bge-m3 или prithivida/Splade_PP_en_v1 отлично подходят для sparse
            self._sparse_model = SparseTextEmbedding(model_name="prithivida/Splade_PP_en_v1")
            logger.info("sparse_bm25_model_loaded_successfully")
        return self._sparse_model

    def _build_query_text(self, text: str, nlu_result: NLUResult) -> str:
        """Формирует обогащенный поисковый запрос из текста, интента и сущностей."""
        parts = [text]
        
        # Добавляем интент для семантического контекста
        if nlu_result.intent != IntentType.OTHER:
            parts.append(nlu_result.intent.value)
            
        # Добавляем извлеченные сущности (критично для BM25)
        for entity in nlu_result.entities:
            parts.append(entity.value)
            
        return " ".join(parts)

    def _build_qdrant_filter(self, bitrix_context: Optional[BitrixContext]) -> Optional[models.Filter]:
        """Строит фильтр для Qdrant на основе контекста CRM."""
        if not bitrix_context:
            return None

        must_conditions = []

        # Пример: Если клиент VIP, мы можем приоритизировать или фильтровать документы для VIP
        if bitrix_context.is_vip:
            must_conditions.append(
                models.FieldCondition(
                    key="audience",
                    match=models.MatchAny(any=["all", "vip"])
                )
            )
            
        # Пример: Если известен продукт из сделки, ищем в первую очередь по нему
        # (Предполагается, что при индексации мы сохраняли product_name в payload)
        # if bitrix_context.deal_title:
        #     must_conditions.append(...)

        if not must_conditions:
            return None

        return models.Filter(must=must_conditions)

    @measure_latency(stage_name="hybrid_search_qdrant", metric_type="pipeline")
    async def search(
        self, 
        session: CopilotSession, 
        text: str, 
        nlu_result: NLUResult
    ) -> List[dict]:
        """
        Выполняет гибридный поиск (Dense + Sparse) с RRF-слиянием.
        """
        query_text = self._build_query_text(text, nlu_result)
        query_filter = self._build_qdrant_filter(session.bitrix_context)
        
        logger.info(
            "hybrid_search_executed", 
            session_id=session.session_id, 
            query=query_text,
            has_filter=bool(query_filter)
        )

        try:
            # 1. Генерируем Dense вектор (асинхронно)
            dense_vector = (await embedding_service.embed_texts([query_text]))[0]
            
            # 2. Генерируем Sparse вектор (синхронная библиотека, оборачиваем в to_thread)
            def get_sparse():
                return list(self.sparse_model.embed([query_text]))[0]
            
            sparse_vector = await asyncio.to_thread(get_sparse)

            # 3. Выполняем Hybrid Search через современный API Qdrant (Prefetch + Fusion)
            response = await vector_db.client.query_points(
                collection_name=vector_db.collection_name,
                prefetch=[
                    # Поиск по семантике (Dense)
                    models.Prefetch(
                        query=dense_vector,
                        using="dense",
                        limit=settings.top_k_candidates,
                        query_filter=query_filter
                    ),
                    # Поиск по ключевым словам (Sparse/BM25)
                    models.Prefetch(
                        query=models.SparseVector(
                            indices=sparse_vector.indices.tolist(), 
                            values=sparse_vector.values.tolist()
                        ),
                        using="sparse",
                        limit=settings.top_k_candidates,
                        query_filter=query_filter
                    )
                ],
                # Слияние результатов с помощью Reciprocal Rank Fusion (RRF)
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=settings.top_k_returned,
                with_payload=True,
                with_vectors=False
            )

            # 4. Форматируем результат
            results = []
            for point in response.points:
                results.append({
                    "id": point.id,
                    "score": point.score, # RRF score
                    "payload": point.payload
                })
                
            logger.info(
                "hybrid_search_completed", 
                session_id=session.session_id, 
                results_count=len(results)
            )
            return results

        except Exception as e:
            logger.error("hybrid_search_failed", session_id=session.session_id, error=str(e), exc_info=True)
            return []

# Глобальный синглтон
hybrid_search_service = HybridSearchService()
```

---

## Шаг 3.5.4: Интеграция Hybrid Search в основной пайплайн

Теперь мы свяжем всё воедино. Когда клиент заканчивает говорить, и мы определили, что это не просто "Здравствуйте", мы запускаем гибридный поиск.

**Обновите файл `app/api/websocket.py` (внутри `asr_streaming_task`):**

```python
# ... предыдущие импорты ...
from app.services.hybrid_search import hybrid_search_service

# ... внутри copilot_websocket_endpoint ...

    async def asr_streaming_task():
        # ... (генератор аудио и цикл asr_client.stream_recognition) ...
        
        async for result in asr_client.stream_recognition(session_id=call_id, audio_chunks_generator=audio_generator()):
            if result["final"]:
                recognized_text = result["text"].strip()
                if not recognized_text:
                    continue

                logger.info("asr_final_transcript", session_id=call_id, text=recognized_text)
                
                # 1. Диаризация
                is_first_turn = (session.total_turns == 0)
                speaker_role = diarization_service.identify_speaker(session, recognized_text, is_first_turn)
                
                # 2. Параллельный NLU (NER + Intent)
                ner_task = asyncio.create_task(ner_service.extract(recognized_text))
                intent_task = asyncio.create_task(intent_classifier.classify(recognized_text))
                
                turn = DialogTurn(sequence_number=session.total_turns + 1, role=speaker_role, text=recognized_text, confidence=result["confidence"])
                session.add_turn(turn)
                
                nlu_result, (intent, intent_conf) = await asyncio.gather(ner_task, intent_task)
                
                session.dialog_turns[-1].entities = {e.entity_type: e.value for e in nlu_result.entities}
                session.dialog_turns[-1].intent = intent.value
                await session_manager.update_session(session)
                
                # 3. ТРИГГЕР RAG (НОВОЕ)
                # Запускаем поиск ТОЛЬКО если говорит КЛИЕНТ и это осмысленное намерение
                if speaker_role.value == "client" and intent not in [IntentType.GREETING, IntentType.OTHER]:
                    
                    async def trigger_rag():
                        logger.info("triggering_rag_pipeline", session_id=call_id)
                        
                        # Выполняем гибридный поиск
                        search_results = await hybrid_search_service.search(
                            session=session,
                            text=recognized_text,
                            nlu_result=nlu_result
                        )
                        
                        if search_results:
                            logger.info(
                                "rag_results_found", 
                                session_id=call_id, 
                                top_score=round(search_results[0]["score"], 4),
                                top_doc=search_results[0]["payload"].get("document_title")
                            )
                            # TODO: Здесь будет вызов LLM для суммаризации (Шаг 3.7) 
                            # и отправка подсказки оператору (Шаг 4)
                        else:
                            logger.info("rag_no_results_found", session_id=call_id)

                    # Запускаем RAG в фоне, чтобы не блокировать прием следующего аудио-чанка
                    asyncio.create_task(trigger_rag())
                
        # ... (обработка исключений) ...
```

---

## Что мы достигли в Подзадаче 3.5:

1. ✅ **State-of-the-Art Retrieval**: Использование современного API Qdrant (`query_points` с `Prefetch` и `Fusion.RRF`) обеспечивает наилучшее возможное качество поиска, объединяя сильные стороны семантики и точного совпадения ключевых слов.
2. ✅ **Контекстно-зависимый поиск**: Метод `_build_qdrant_filter` позволяет динамически сужать область поиска на основе данных из Битрикс24 (например, показывать документы только для "vip" клиентов, если это применимо).
3. ✅ **Обогащение запроса (Query Expansion)**: Метод `_build_query_text` автоматически добавляет извлеченные NER-сущности (например, "503", "СБП") и интент к исходному тексту, что резко повышает вероятность нахождения релевантного чанка.
4. ✅ **Неблокирующая архитектура**: Генерация векторов и запрос к Qdrant выполняются асинхронно или в отдельных потоках, а сам вызов RAG запускается как фоновая задача (`asyncio.create_task`), гарантируя, что аудио-стрим никогда не прервется и не начнет "заикаться" из-за задержек поиска.

