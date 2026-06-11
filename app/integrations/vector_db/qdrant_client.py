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
        self.dense_vector_size = 1024
        logger.info("vector_db_service_initialized")

    async def ensure_collection(self) -> None:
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

    async def upsert_chunks(
        self,
        payloads: list[KnowledgeChunkPayload],
        vectors: list[list[float]]
    ) -> None:
        if len(payloads) != len(vectors):
            raise ValueError("Количество payload и векторов должно совпадать")

        points = [
            models.PointStruct(
                id=idx,
                vector={"dense": vector} if not isinstance(vector, dict) else vector,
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

    async def upsert_hybrid_chunks(
        self,
        payloads: list[KnowledgeChunkPayload],
        dense_vectors: list[list[float]],
        sparse_vectors: list
    ) -> None:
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

    async def delete_by_document_id(self, document_id: str) -> None:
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

vector_db = VectorDBService()
