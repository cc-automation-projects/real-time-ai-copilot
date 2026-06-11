import asyncio
from typing import Any

from fastembed import SparseTextEmbedding
from qdrant_client.http import models

from app.core.config import settings
from app.core.logger import logger
from app.core.resilience import fallback_on_error
from app.core.telemetry import tracer
from app.core.utils.performance import measure_latency
from app.integrations.vector_db.qdrant_client import vector_db
from app.models.nlu import IntentType, NLUResult
from app.models.session import BitrixContext, CopilotSession
from app.services.embedding import embedding_service
from app.services.llm_summarizer import llm_summarizer
from app.services.reranker import reranker_service
from app.services.semantic_cache import semantic_cache


class HybridSearchService:
    def __init__(self):
        self._sparse_model: SparseTextEmbedding | None = None
        logger.info("hybrid_search_service_initialized")

    @property
    def sparse_model(self) -> SparseTextEmbedding:
        if self._sparse_model is None:
            logger.info("loading_sparse_bm25_model (prithivida/Splade_PP_en_v1)...")
            self._sparse_model = SparseTextEmbedding(model_name="prithivida/Splade_PP_en_v1")
            logger.info("sparse_bm25_model_loaded_successfully")
        return self._sparse_model

    def _build_query_text(self, text: str, nlu_result: NLUResult) -> str:
        parts = [text]
        if nlu_result.intent != IntentType.OTHER:
            parts.append(nlu_result.intent.value)
        for entity in nlu_result.entities:
            parts.append(entity.value)
        return " ".join(parts)

    def _build_qdrant_filter(self, bitrix_context: BitrixContext | None) -> models.Filter | None:
        if not bitrix_context:
            return None
        must_conditions = []
        if bitrix_context.is_vip:
            must_conditions.append(
                models.FieldCondition(
                    key="audience",
                    match=models.MatchAny(any=["all", "vip"])
                )
            )
        if not must_conditions:
            return None
        return models.Filter(must=must_conditions)

    @measure_latency(stage_name="full_rag_pipeline_with_cache", metric_type="pipeline")
    @fallback_on_error(
        fallback_value={
            "status": "degraded",
            "suggestion_text": "Система поиска временно недоступна. Пожалуйста, используйте ручную базу знаний или уточните детали у клиента.",
            "sources": [],
            "confidence": 0.0
        },
        error_msg="RAG pipeline critical failure"
    )
    async def search_and_summarize(
        self,
        session: CopilotSession,
        text: str,
        nlu_result: NLUResult
    ) -> dict[str, Any]:
        with tracer.start_as_current_span("full_rag_pipeline") as span:
            span.set_attribute("session_id", session.session_id)
            span.set_attribute("intent", nlu_result.intent.value)

            query_text = self._build_query_text(text, nlu_result)

            dense_vector = (await embedding_service.embed_texts([query_text]))[0]

            cached_answer = await semantic_cache.get_cached_answer(query_text, dense_vector)
            if cached_answer:
                return {
                    "status": "success",
                    "suggestion_text": cached_answer,
                    "sources": [{"title": "Кэш (повторяющийся вопрос)", "score": 1.0}],
                    "confidence": 1.0,
                    "from_cache": True
                }

            query_filter = self._build_qdrant_filter(session.bitrix_context)

            def get_sparse():
                return next(iter(self.sparse_model.embed([query_text])))
            sparse_vector = await asyncio.to_thread(get_sparse)

            try:
                response = await asyncio.wait_for(
                    vector_db.client.query_points(
                        collection_name=vector_db.collection_name,
                        prefetch=[
                            models.Prefetch(query=dense_vector, using="dense", limit=settings.top_k_candidates, query_filter=query_filter),
                            models.Prefetch(query=models.SparseVector(indices=sparse_vector.indices.tolist(), values=sparse_vector.values.tolist()), using="sparse", limit=settings.top_k_candidates, query_filter=query_filter)
                        ],
                        query=models.FusionQuery(fusion=models.Fusion.RRF),
                        limit=settings.top_k_candidates,
                        with_payload=True,
                        with_vectors=False
                    ),
                    timeout=1.5
                )
            except TimeoutError:
                logger.error("qdrant_query_timeout", session_id=session.session_id)
                raise

            raw_results = [{"id": point.id, "score": point.score, "payload": point.payload} for point in response.points]

            if not raw_results:
                return {"status": "no_results", "suggestion_text": "Информация не найдена."}

            with tracer.start_as_current_span("reranking"):
                reranked_results = await reranker_service.rerank(query_text, raw_results)

            with tracer.start_as_current_span("llm_summarization"):
                final_text = await llm_summarizer.summarize(
                    client_query=text,
                    context=session.bitrix_context,
                    rag_chunks=reranked_results[:3]
                )

            await semantic_cache.save_to_cache(query_text, dense_vector, final_text)

            return {
                "status": "success",
                "suggestion_text": final_text,
                "sources": [{"title": r["payload"]["document_title"], "score": r["score"]} for r in reranked_results[:3]],
                "confidence": reranked_results[0]["score"] if reranked_results else 0.0,
                "from_cache": False
            }

hybrid_search_service = HybridSearchService()
