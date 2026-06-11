import asyncio

from fastembed import SparseTextEmbedding
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import settings
from app.core.logger import logger
from app.integrations.knowledge_base.confluence_client import confluence_client
from app.integrations.vector_db.qdrant_client import vector_db
from app.models.knowledge import DocumentType, KnowledgeChunkPayload
from app.services.embedding import embedding_service


class KBSyncService:
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size_tokens,
            chunk_overlap=settings.chunk_overlap_tokens,
            length_function=len
        )
        self._sparse_model: SparseTextEmbedding | None = None

    @property
    def sparse_model(self) -> SparseTextEmbedding:
        if self._sparse_model is None:
            self._sparse_model = SparseTextEmbedding(model_name="prithivida/Splade_PP_en_v1")
        return self._sparse_model

    async def sync_document(self, document_id: str, event_type: str) -> None:
        try:
            if event_type == "page_deleted":
                logger.info("deleting_document_chunks", document_id=document_id)
                await vector_db.delete_by_document_id(document_id)
                return

            doc_data = await confluence_client.get_page_content(document_id)
            if not doc_data:
                logger.error("failed_to_fetch_kb_content", document_id=document_id)
                return

            await vector_db.delete_by_document_id(document_id)

            chunks = self.text_splitter.split_text(doc_data["content"])
            if not chunks:
                return

            dense_vectors = await embedding_service.embed_texts(chunks)

            def _get_sparse():
                return [{"indices": sv.indices.tolist(), "values": sv.values.tolist()} for sv in self.sparse_model.embed(chunks)]
            sparse_vectors = await asyncio.to_thread(_get_sparse)

            payloads = []
            for chunk_text in chunks:
                payloads.append(
                    KnowledgeChunkPayload(
                        document_id=document_id,
                        document_title=doc_data["title"],
                        document_type=DocumentType.REGULATION,
                        chunk_text=chunk_text,
                        source_url=doc_data.get("url"),
                    )
                )

            await vector_db.upsert_hybrid_chunks(payloads, dense_vectors, sparse_vectors)

            logger.info("document_synced_successfully", document_id=document_id, chunks_count=len(chunks))

        except Exception as e:
            logger.error("document_sync_failed", document_id=document_id, error=str(e), exc_info=True)

kb_sync_service = KBSyncService()
