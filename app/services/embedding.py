import asyncio

from sentence_transformers import SentenceTransformer

from app.core.config import settings
from app.core.logger import logger


class EmbeddingService:
    def __init__(self):
        self._model: SentenceTransformer | None = None
        logger.info("embedding_service_initialized_lazy")

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            logger.info(f"loading_embedding_model: {settings.embedding_model_name}")
            self._model = SentenceTransformer(settings.embedding_model_name, device="cpu")
            logger.info("embedding_model_loaded_successfully")
        return self._model

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        def _encode():
            embeddings = self.model.encode(
                texts,
                convert_to_numpy=True,
                show_progress_bar=False,
                batch_size=32
            )
            return embeddings.tolist()

        return await asyncio.to_thread(_encode)

embedding_service = EmbeddingService()
