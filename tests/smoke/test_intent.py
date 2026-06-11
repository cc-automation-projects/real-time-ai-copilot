import asyncio
import time
from app.services.intent_classifier import intent_classifier

async def test_intent_classification():
    test_cases = [
        "Здравствуйте, добрый день!",
        "У меня перестал работать роутер, мигает красная лампочка",
        "Я хочу отменить подписку и вернуть деньги за последний месяц",
        "Это слишком дорого, у конкурентов дешевле",
        "А какие условия у тарифа Премиум и есть ли там безлимит?",
        "Ну ладно, спасибо, всего доброго"
    ]

    _ = intent_classifier.zero_shot_pipeline

    print("Начинаем тестирование классификации намерений...\n")

    for text in test_cases:
        print(f"Текст: '{text}'")
        start_time = time.perf_counter()

        intent, confidence = await intent_classifier.classify(text)

        duration_ms = (time.perf_counter() - start_time) * 1000
        print(f"Результат: {intent.value} (уверенность: {confidence:.2f})")
        print(f"Время обработки: {duration_ms:.2f} мс\n")

if __name__ == "__main__":
    asyncio.run(test_intent_classification())
