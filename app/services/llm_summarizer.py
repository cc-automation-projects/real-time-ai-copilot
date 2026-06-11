import asyncio
from typing import Any

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_fixed

from app.core.config import settings
from app.core.logger import logger
from app.core.utils.performance import measure_latency
from app.models.session import BitrixContext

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
        self.client = httpx.AsyncClient(timeout=settings.llm_timeout_sec)
        self.endpoint = "https://llm.api.cloud.yandex.net/foundationModels/v1/completion"
        logger.info("llm_summarizer_service_initialized")

    def _build_user_prompt(self, client_query: str, context: BitrixContext | None, rag_chunks: list[dict[str, Any]]) -> str:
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
    async def summarize(self, client_query: str, context: BitrixContext | None, rag_chunks: list[dict[str, Any]]) -> str:
        if not rag_chunks:
            return "База знаний не содержит релевантной информации. Уточните детали у клиента."

        user_prompt = self._build_user_prompt(client_query, context, rag_chunks)

        payload = {
            "modelUri": f"gpt://{settings.yandex_cloud_folder_id}/{settings.yandex_gpt_model_uri}",
            "completionOptions": {
                "stream": False,
                "temperature": settings.llm_temperature,
                "maxTokens": "500"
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
            response = await asyncio.wait_for(
                self.client.post(self.endpoint, json=payload, headers=headers),
                timeout=settings.llm_timeout_sec
            )
            response.raise_for_status()
            data = response.json()

            result_text = data["result"]["alternatives"][0]["message"]["text"]
            logger.info("llm_summarization_success", tokens_usage=data["result"].get("usage", {}))
            return result_text.strip()

        except TimeoutError:
            logger.warning("llm_summarization_timeout_fallback_to_raw")
            return self._fallback_to_raw_chunks(rag_chunks)
        except httpx.HTTPStatusError as e:
            logger.error("llm_http_error", status=e.response.status_code, text=e.response.text)
            return self._fallback_to_raw_chunks(rag_chunks)
        except Exception as e:
            logger.error("llm_unexpected_error", error=str(e), exc_info=True)
            return self._fallback_to_raw_chunks(rag_chunks)

    def _fallback_to_raw_chunks(self, rag_chunks: list[dict[str, Any]]) -> str:
        top_chunk = rag_chunks[0]["payload"]
        return (
            f"⚠️ Суммаризация недоступна (таймаут). Вот исходный фрагмент из базы знаний:\n\n"
            f"**{top_chunk['document_title']}**\n"
            f"{top_chunk['chunk_text'][:300]}..."
        )

llm_summarizer = LLMSummarizerService()
