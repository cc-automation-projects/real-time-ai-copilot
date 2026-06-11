import asyncio
from app.services.reranker import reranker_service

async def test_reranker_logic():
    query = "ошибка 503 при оплате через СБП верните деньги"

    mock_qdrant_results = [
        {
            "id": 1,
            "score": 0.85,
            "payload": {"chunk_text": "Общие условия возврата средств за услуги связи регламентируются договором.", "document_title": "Общие условия"}
        },
        {
            "id": 2,
            "score": 0.70,
            "payload": {"chunk_text": "При возникновении ошибки 503 в системе СБП, транзакция не проводится. Возврат средств осуществляется автоматически в течение 3 рабочих дней.", "document_title": "Регламент СБП"}
        },
        {
            "id": 3,
            "score": 0.65,
            "payload": {"chunk_text": "Для подключения СБП обратитесь в личный кабинет.", "document_title": "Подключение СБП"}
        }
    ]

    print(f"Запрос: '{query}'\n")
    print("--- ДО реранкинга (порядок Qdrant) ---")
    for doc in mock_qdrant_results:
        print(f"[{doc['id']}] Скор: {doc['score']:.2f} | {doc['payload']['document_title']}")

    reranked_results = await reranker_service.rerank(query, mock_qdrant_results)

    print("\n--- ПОСЛЕ реранкинга (Cross-Encoder) ---")
    for i, doc in enumerate(reranked_results):
        print(f"Топ-{i+1} | Скор: {doc['score']:.4f} | {doc['payload']['document_title']}")
        print(f"       Текст: {doc['payload']['chunk_text'][:80]}...")

if __name__ == "__main__":
    asyncio.run(test_reranker_logic())
