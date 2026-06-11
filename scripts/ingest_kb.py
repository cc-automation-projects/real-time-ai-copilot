import asyncio
import json
import uuid
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from fastembed import SparseTextEmbedding
from app.core.config import settings
from app.core.logger import setup_logger, logger
from app.models.knowledge import KnowledgeChunkPayload, DocumentType
from app.services.embedding import embedding_service
from app.integrations.vector_db.qdrant_client import vector_db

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
    logger.info("starting_knowledge_base_hybrid_ingestion")

    await vector_db.ensure_collection()
    _ = embedding_service.model
    sparse_model = SparseTextEmbedding(model_name="prithivida/Splade_PP_en_v1")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size_tokens,
        chunk_overlap=settings.chunk_overlap_tokens,
        length_function=len
    )

    all_payloads = []
    all_texts = []

    for doc in MOCK_DOCUMENTS:
        logger.info("processing_document", doc_id=doc["id"], title=doc["title"])

        await vector_db.delete_by_document_id(doc["id"])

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

    if all_texts:
        logger.info("generating_dense_and_sparse_embeddings", count=len(all_texts))
        dense_vectors = await embedding_service.embed_texts(all_texts)

        sparse_vectors = []
        for text in all_texts:
            sparse_vector = list(sparse_model.embed([text]))[0]
            sparse_vectors.append({
                "indices": sparse_vector.indices.tolist(),
                "values": sparse_vector.values.tolist()
            })

        logger.info("upserting_hybrid_to_qdrant")
        await vector_db.upsert_hybrid_chunks(all_payloads, dense_vectors, sparse_vectors)

    logger.info("knowledge_base_hybrid_ingestion_completed_successfully")

if __name__ == "__main__":
    asyncio.run(main())
