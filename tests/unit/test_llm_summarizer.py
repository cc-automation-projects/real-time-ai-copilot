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
    asyncio.run(test_summarization())
