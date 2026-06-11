import asyncio
import time
from app.services.ner import ner_service

async def test_ner_extraction():
    test_cases = [
        "У меня ошибка 503 при оплате, верните 500 рублей",
        "Здравствуйте, я хочу подключить тариф Супер-Интернет с 15 числа",
        "Мой номер +7 (900) 123-45-67, перезвоните в компанию Ромашка"
    ]

    _ = ner_service.ner_pipeline

    for text in test_cases:
        print(f"\nТекст: '{text}'")
        start_time = time.perf_counter()

        result = await ner_service.extract(text)

        duration_ms = (time.perf_counter() - start_time) * 1000
        print(f"Время обработки: {duration_ms:.2f} мс")

        if result.entities:
            print("Найденные сущности:")
            for entity in result.entities:
                print(f"  - {entity.entity_type}: '{entity.value}' (уверенность: {entity.confidence:.2f})")
        else:
            print("Сущности не найдены.")

if __name__ == "__main__":
    asyncio.run(test_ner_extraction())
