import asyncio
import time
from app.services.semantic_cache import semantic_cache
from app.services.embedding import embedding_service

async def test_cache_performance():
    query = "Как вернуть деньги за ошибку 503 в СБП?"

    embedding = (await embedding_service.embed_texts([query]))[0]

    print("1. Первый запрос (Cache Miss)")
    start_time = time.perf_counter()
    result1 = await semantic_cache.get_cached_answer(query, embedding)
    miss_duration_ms = (time.perf_counter() - start_time) * 1000
    print(f"   Результат: {result1}")
    print(f"   Задержка: {miss_duration_ms:.2f} мс\n")

    print("2. Сохраняем ответ в кэш")
    mock_llm_answer = "- Суть: Ошибка 503.\n- Решение: Возврат автоматический за 3 дня."
    await semantic_cache.save_to_cache(query, embedding, mock_llm_answer)
    print("   Сохранено.\n")

    print("3. Второй запрос (Cache Hit)")
    start_time = time.perf_counter()
    result2 = await semantic_cache.get_cached_answer(query, embedding)
    hit_duration_ms = (time.perf_counter() - start_time) * 1000
    print(f"   Результат: {result2}")
    print(f"   Задержка: {hit_duration_ms:.2f} мс\n")

    print(f"Экономия: {(miss_duration_ms - hit_duration_ms):.2f} мс (в реальном пайплайне ~1000 мс)")

if __name__ == "__main__":
    asyncio.run(test_cache_performance())
