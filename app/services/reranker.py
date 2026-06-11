import asyncio
from typing import Any

from sentence_transformers import CrossEncoder

from app.core.config import settings
from app.core.logger import logger
from app.core.utils.performance import measure_latency


class RerankerService:
    def __init__(self):
        self._model: CrossEncoder = None
        logger.info("reranker_service_initialized_lazy")

    @property
    def model(self) -> CrossEncoder:
        if self._model is None:
            logger.info(f"loading_reranker_model: {settings.reranker_model_name}")
            self._model = CrossEncoder(settings.reranker_model_name, device="cpu")
            logger.info("reranker_model_loaded_successfully")
        return self._model

    @measure_latency(stage_name="reranking", metric_type="pipeline")
    async def rerank(
        self,
        query_text: str,
        documents: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        if not documents:
            return []

        pairs = [
            [query_text, doc["payload"]["chunk_text"]]
            for doc in documents
        ]

        def _predict_scores():
            return self.model.predict(pairs, batch_size=16, show_progress_bar=False)

        try:
            scores = await asyncio.to_thread(_predict_scores)
        except Exception as e:
            logger.error("reranker_prediction_failed", error=str(e), exc_info=True)
            return documents[:settings.top_k_returned]

        reranked_docs = []
        for doc, score in zip(documents, scores):
            reranked_docs.append({
                "id": doc["id"],
                "score": float(score),
                "payload": doc["payload"]
            })

        reranked_docs.sort(key=lambda x: x["score"], reverse=True)

        final_docs = [
            doc for doc in reranked_docs
            if doc["score"] >= settings.reranker_confidence_threshold
        ][:settings.top_k_returned]

        logger.info(
            "reranking_completed",
            input_count=len(documents),
            output_count=len(final_docs),
            top_score=round(final_docs[0]["score"], 4) if final_docs else 0.0
        )

        return final_docs

reranker_service = RerankerService()
