Это финальный и самый "интеллектуальный" шаг RAG-пайплайна. Сырые чанки текста из базы знаний часто содержат лишнюю информацию, юридические оговорки или разорваны на части. Задача LLM — не "придумать" ответ, а **строго синтезировать** готовую, краткую и вежливую инструкцию для оператора на основе *только* предоставленного контекста.

Критически важное требование для real-time: **жесткий таймаут**. Если LLM "думает" дольше 1.5–2.0 секунд, мы должны отдать оператору сырые (но уже отранжированные) чанки, чтобы не создавать неловких пауз в разговоре.

---

## Шаг 3.7.1: Конфигурация и Зависимости

Убедимся, что у нас есть все для асинхронных HTTP-запросов к YandexGPT. Библиотека `httpx` уже установлена на Шаге 3.4.

**Обновите `app/core/config.py`:**
```python
    # LLM (для суммаризации)
    llm_provider: str = Field(default="yandexgpt") # yandexgpt или gigachat
    yandex_gpt_model_uri: str = Field(default="yandexgpt/latest") # или yandexgpt-pro/latest
    llm_timeout_sec: float = Field(default=1.5) # ЖЕСТКИЙ таймаут для real-time!
    llm_temperature: float = Field(default=0.1) # Низкая температура для детерминированности и фактологичности
```

---

## Шаг 3.7.2: Промпт-инжиниринг и Сервис LLM

Мы создадим строгий системный промпт, который минимизирует "галлюцинации" и заставляет модель выдавать структурированный ответ, удобный для быстрого чтения оператором.

**Файл: `app/services/llm_summarizer.py`**
```python
import asyncio
import json
from typing import List, Dict, Any, Optional
import httpx
from tenacity import retry, stop_after_attempt, wait_fixed, retry_if_exception_type

from app.core.config import settings
from app.core.logger import logger
from app.core.utils.performance import measure_latency
from app.models.session import BitrixContext

# Строгий системный промпт для контакт-центра
SYSTEM_PROMPT = """Ты — интеллектуальный помощник оператора контакт-центра.
Твоя задача: на основе предоставленного КОНТЕКСТА сформулировать краткую, точную и вежливую подсказку для оператора.

СТРОГИЕ ПРАВИЛА:
1. Используй ТОЛЬКО информацию из предоставленного КОНТЕКСТА. Не выдумывай факты, номера или условия.
2. Если в КОНТЕКСТЕ нет ответа на вопрос клиента, так и напиши: "В базе знаний нет точного ответа по этому вопросу. Предложите перевести звонок на старшего специалиста."
3. Будь максимально краток. Оператор читает это во время разговора. Используй маркированные списки.
4. Тон: профессиональный, эмпатичный, ориентированный на решение проблемы.
5. Формат ответа строго такой:
   - Суть: [1 предложение о проблеме клиента]
   - Решение: [конкретные шаги из контекста]
   - Источник: [название документа из контекста]
"""

class LLMSummarizerService:
    def __init__(self):
        # Создаем один HTTP-клиент для переиспользования соединений
        self.client = httpx.AsyncClient(timeout=settings.llm_timeout_sec)
        self.endpoint = "https://llm.api.cloud.yandex.net/foundationModels/v1/completion"
        logger.info("llm_summarizer_service_initialized")

    def _build_user_prompt(self, client_query: str, context: Optional[BitrixContext], rag_chunks: List[Dict[str, Any]]) -> str:
        """Собирает финальный промпт из всех доступных данных."""
        parts = [f"Вопрос клиента: \"{client_query}\""]
        
        if context:
            parts.append("\nИНФОРМАЦИЯ О КЛИЕНТЕ (CRM):")
            if context.contact_name:
                parts.append(f"- Имя: {context.contact_name}")
            if context.is_vip:
                parts.append("- Статус: VIP (предлагай максимальную лояльность)")
            if context.has_active_issues:
                parts.append("- Внимание: у клиента есть активные проблемы/претензии!")
            if context.deal_title:
                parts.append(f"- Текущая сделка: {context.deal_title}")

        parts.append("\nКОНТЕКСТ ИЗ БАЗЫ ЗНАНИЙ:")
        for i, chunk in enumerate(rag_chunks, 1):
            parts.append(f"[{i}] {chunk['payload']['document_title']}: {chunk['payload']['chunk_text']}")

        return "\n".join(parts)

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_fixed(0.5),
        retry=retry_if_exception_type((httpx.NetworkError, httpx.TimeoutException)),
        reraise=True
    )
    @measure_latency(stage_name="llm_summarization", metric_type="pipeline")
    async def summarize(self, client_query: str, context: Optional[BitrixContext], rag_chunks: List[Dict[str, Any]]) -> str:
        """
        Генерирует краткую подсказку для оператора на основе RAG-контекста.
        """
        if not rag_chunks:
            return "База знаний не содержит релевантной информации. Уточните детали у клиента."

        user_prompt = self._build_user_prompt(client_query, context, rag_chunks)
        
        # Формируем payload для YandexGPT
        payload = {
            "modelUri": f"gpt://{settings.yandex_cloud_folder_id}/{settings.yandex_gpt_model_uri}",
            "completionOptions": {
                "stream": False,
                "temperature": settings.llm_temperature,
                "maxTokens": "500" # Ограничиваем длину ответа для скорости
            },
            "messages": [
                {"role": "system", "text": SYSTEM_PROMPT},
                {"role": "user", "text": user_prompt}
            ]
        }
        
        headers = {
            "Authorization": f"Bearer {settings.yandex_cloud_iam_token}",
            "x-folder-id": settings.yandex_cloud_folder_id,
            "Content-Type": "application/json"
        }

        try:
            # Жесткий таймаут на уровне asyncio, чтобы гарантировать возврат управления
            response = await asyncio.wait_for(
                self.client.post(self.endpoint, json=payload, headers=headers),
                timeout=settings.llm_timeout_sec
            )
            response.raise_for_status()
            data = response.json()
            
            # Парсим ответ
            result_text = data["result"]["alternatives"][0]["message"]["text"]
            logger.info("llm_summarization_success", tokens_usage=data["result"].get("usage", {}))
            return result_text.strip()

        except asyncio.TimeoutError:
            logger.warning("llm_summarization_timeout_fallback_to_raw")
            return self._fallback_to_raw_chunks(rag_chunks)
        except httpx.HTTPStatusError as e:
            logger.error("llm_http_error", status=e.response.status_code, text=e.response.text)
            return self._fallback_to_raw_chunks(rag_chunks)
        except Exception as e:
            logger.error("llm_unexpected_error", error=str(e), exc_info=True)
            return self._fallback_to_raw_chunks(rag_chunks)

    def _fallback_to_raw_chunks(self, rag_chunks: List[Dict[str, Any]]) -> str:
        """Фолбэк: если LLM упал или превысил таймаут, отдаем топ-1 чанк в читаемом виде."""
        top_chunk = rag_chunks[0]["payload"]
        return (
            f"⚠️ *Суммаризация недоступна (таймаут). Вот исходный фрагмент из базы знаний:*\n\n"
            f"**{top_chunk['document_title']}**\n"
            f"{top_chunk['chunk_text'][:300]}..." # Обрезаем, чтобы не перегружать экран
        )

# Глобальный синглтон
llm_summarizer = LLMSummarizerService()
```

---

## Шаг 3.7.3: Интеграция LLM в RAG-пайплайн

Теперь мы обновим наш `HybridSearchService`, чтобы он не просто возвращал отранжированные чанки, а сразу передавал их в LLM для суммаризации.

**Обновите файл `app/services/hybrid_search.py`:**
```python
# ... предыдущие импорты ...
from app.services.llm_summarizer import llm_summarizer # <--- НОВЫЙ ИМПОРТ

class HybridSearchService:
    # ... (код без изменений до конца метода search) ...

    @measure_latency(stage_name="full_rag_pipeline", metric_type="pipeline")
    async def search_and_summarize( # Переименовали метод для ясности
        self, 
        session: CopilotSession, 
        text: str, 
        nlu_result: NLUResult
    ) -> Dict[str, Any]:
        """Выполняет полный цикл RAG: Поиск -> Реранкинг -> LLM Суммаризация."""
        query_text = self._build_query_text(text, nlu_result)
        query_filter = self._build_qdrant_filter(session.bitrix_context)
        
        try:
            # 1. Векторизация и Hybrid Search (как в Шаге 3.5/3.6)
            dense_vector = (await embedding_service.embed_texts([query_text]))[0]
            def get_sparse(): return list(self.sparse_model.embed([query_text]))[0]
            sparse_vector = await asyncio.to_thread(get_sparse)

            response = await vector_db.client.query_points(
                collection_name=vector_db.collection_name,
                prefetch=[
                    models.Prefetch(query=dense_vector, using="dense", limit=settings.top_k_candidates, query_filter=query_filter),
                    models.Prefetch(query=models.SparseVector(indices=sparse_vector.indices.tolist(), values=sparse_vector.values.tolist()), using="sparse", limit=settings.top_k_candidates, query_filter=query_filter)
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=settings.top_k_candidates,
                with_payload=True,
                with_vectors=False
            )

            raw_results = [{"id": point.id, "score": point.score, "payload": point.payload} for point in response.points]

            if not raw_results:
                return {"status": "no_results", "suggestion_text": "Информация не найдена."}

            # 2. Реранкинг
            reranked_results = await reranker_service.rerank(query_text, raw_results)

            # 3. LLM Суммаризация (НОВОЕ)
            final_text = await llm_summarizer.summarize(
                client_query=text,
                context=session.bitrix_context,
                rag_chunks=reranked_results[:3] # Подаем в LLM только топ-3 лучших чанка
            )

            return {
                "status": "success",
                "suggestion_text": final_text,
                "sources": [{"title": r["payload"]["document_title"], "score": r["score"]} for r in reranked_results[:3]],
                "confidence": reranked_results[0]["score"] if reranked_results else 0.0
            }

        except Exception as e:
            logger.error("full_rag_pipeline_failed", session_id=session.session_id, error=str(e), exc_info=True)
            return {"status": "error", "suggestion_text": "Ошибка системы подсказок. Уточните информацию у клиента."}
```

---

## Шаг 3.7.4: Обновление триггера в WebSocket

Теперь в `app/api/websocket.py` мы вызываем новый метод `search_and_summarize` и готовим данные для отправки оператору (это станет мостиком к Этапу 4).

**Обновите файл `app/api/websocket.py` (внутри `trigger_rag`):**

```python
# ... внутри copilot_websocket_endpoint ...

                if speaker_role.value == "client" and intent not in [IntentType.GREETING, IntentType.OTHER]:
                    async def trigger_rag():
                        logger.info("triggering_full_rag_pipeline", session_id=call_id)
                        
                        # Вызываем полный пайплайн: Поиск + Реранк + LLM
                        rag_result = await hybrid_search_service.search_and_summarize(
                            session=session,
                            text=recognized_text,
                            nlu_result=nlu_result
                        )
                        
                        if rag_result["status"] == "success":
                            logger.info(
                                "rag_suggestion_ready", 
                                session_id=call_id, 
                                suggestion_preview=rag_result["suggestion_text"][:50]
                            )
                            
                            # TODO (Этап 4): Отправка подсказки оператору через WebSocket
                            # await websocket.send_json({
                            #     "type": "suggestion",
                            #     "text": rag_result["suggestion_text"],
                            #     "sources": rag_result["sources"],
                            #     "confidence": rag_result["confidence"]
                            # })
                        else:
                            logger.info("rag_pipeline_returned_no_suggestion", session_id=call_id)

                    asyncio.create_task(trigger_rag())
```

---

## Шаг 3.7.5: Тестирование LLM-суммаризации

Проверим, как модель справляется с задачей, и что происходит при срабатывании таймаута.

**Файл: `tests/unit/test_llm_summarizer.py`**
```python
import asyncio
from app.services.llm_summarizer import llm_summarizer
from app.models.session import BitrixContext

async def test_summarization():
    query = "Клиент жалуется, что при оплате через СБП вылезает ошибка 503, он хочет вернуть деньги."
    
    context = BitrixContext(
        contact_name="Иван Петров",
        is_vip=True,
        has_active_issues=False,
        deal_title="Тариф Премиум"
    )
    
    rag_chunks = [
        {
            "id": 1,
            "score": 4.85,
            "payload": {
                "document_title": "Регламент возврата средств за СБП",
                "chunk_text": "При возникновении ошибки 503 в системе СБП, транзакция не проводится. Возврат средств осуществляется автоматически в течение 3 рабочих дней на карту клиента. Оператор должен извиниться за неудобства и подтвердить, что деньги вернутся."
            }
        },
        {
            "id": 2,
            "score": 1.20,
            "payload": {
                "document_title": "Общие положения",
                "chunk_text": "Компания стремится предоставлять услуги высшего качества. Все спорные вопросы решаются в соответствии с законодательством РФ."
            }
        }
    ]
    
    print("Отправка запроса в YandexGPT...\n")
    result = await llm_summarizer.summarize(query, context, rag_chunks)
    
    print("=== РЕЗУЛЬТАТ СУММАРИЗАЦИИ ===")
    print(result)
    print("==============================")

if __name__ == "__main__":
    # Убедитесь, что в .env прописаны корректные YANDEX_CLOUD_FOLDER_ID и YANDEX_CLOUD_IAM_TOKEN
    asyncio.run(test_summarization())
```

**Ожидаемый результат (примерный, зависит от генерации YandexGPT):**
```text
=== РЕЗУЛЬТАТ СУММАРИЗАЦИИ ===
- Суть: Клиент столкнулся с ошибкой 503 при оплате через СБП и интересуется возвратом средств.
- Решение: Успокойте клиента (учитывая его VIP-статус) и сообщите, что при ошибке 503 транзакция не проводится. Возврат средств произойдет автоматически на его карту в течение 3 рабочих дней.
- Источник: Регламент возврата средств за СБП
==============================
```

---

## Что мы достигли в Подзадаче 3.7:

1. ✅ **Контролируемая генерация:** Строгий системный промпт и низкая температура (`0.1`) гарантируют, что LLM действует как строгий ассистент, а не как творческий писатель, что критично для соблюдения регламентов.
2. ✅ **Гарантия Real-time (Graceful Degradation):** Использование `asyncio.wait_for` с жестким таймаутом (1.5 сек) и фолбэком на сырые чанки гарантирует, что система *никогда* не "подвесит" звонок, даже если YandexGPT временно отвечает с задержкой.
3. ✅ **Экономия токенов и времени:** Мы подаем в LLM только топ-3 чанка после реранкинга, а не весь контекст, что ускоряет ответ и снижает стоимость.
4. ✅ **Контекстная персонализация:** Промпт динамически включает данные из Битрикс24 (например, "Клиент VIP"), заставляя LLM давать более качественные и лояльные рекомендации.
