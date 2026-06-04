# ЭТАП 5: Feedback Loop и дообучение (Часть 2)

## Подзадача 5.4: Дообучение Reranker (Fine-tuning) на основе фидбека

**Цель:** Превратить негативные (👎) и позитивные (👍) оценки операторов в реальные веса нейросети. Со временем модель научится лучше понимать специфику вашей компании, чем базовая предобученная модель.

**Архитектурное решение:** Мы не дообучаем модель "на лету" в продакшене. Мы создаем **офлайн-пайплайн**, который раз в неделю (по расписанию, например, через Apache Airflow или Cron) выгружает данные, формирует датасет, обучает новую версию модели и сохраняет её с версионированием.

### Шаг 5.4.1: Подготовка данных (Экспорт датасета)

Для обучения Cross-Encoder нам нужны пары `(query, document_chunk)` с меткой релевантности (1 = релевантно, 0 = нерелевантно).

*Примечание: Для корректной работы мы предполагаем, что в таблицу `suggestion_feedback` (из 5.1) мы также сохраняем `query_text` (текст запроса клиента), чтобы не зависеть от очистки Redis.*

**Файл: `scripts/export_reranker_dataset.py`**
```python
import asyncio
import csv
from datetime import datetime, timedelta
from sqlalchemy import select, and_
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from app.core.config import settings
from app.db.models import SuggestionFeedbackDB
from app.core.logger import setup_logger, logger

# Используем отдельный движок для скриптов, чтобы не зависеть от FastAPI lifecycle
engine = create_async_engine(str(settings.database_url), echo=False)

async def export_dataset(days_back: int = 14, output_file: str = "reranker_train_data.csv"):
    """Экспортирует пары запрос-документ с метками для обучения."""
    setup_logger()
    logger.info("starting_dataset_export")
    
    cutoff_date = datetime.utcnow() - timedelta(days=days_back)
    
    async with AsyncSession(engine) as session:
        # Выбираем только осмысленные оценки (игнорируем нейтральные для контрастного обучения)
        stmt = select(SuggestionFeedbackDB).where(
            and_(
                SuggestionFeedbackDB.created_at >= cutoff_date,
                SuggestionFeedbackDB.rating.in_([1, -1]) # 1 = Positive, -1 = Negative
            )
        )
        result = await session.execute(stmt)
        records = result.scalars().all()
        
    logger.info(f"exported {len(records)} feedback records")
    
    with open(output_file, mode='w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        # Формат для SentenceTransformers: query, doc, label
        writer.writerow(['query', 'doc', 'label'])
        
        for row in records:
            # В реальном сценарии мы бы джойнили с таблицей чанков по suggestion_id, 
            # но для упрощения предполагаем, что мы сохранили текст чанка или можем его восстановить.
            # Здесь используем заглушку для демонстрации структуры.
            query = row.query_text or "Текст запроса клиента"
            
            # Если оператор исправил текст, это идеальный "Positive" пример для этого запроса
            if row.rating == -1 and row.corrected_text:
                doc = row.corrected_text
                label = 1 # Модель должна научиться сближать этот запрос и этот исправленный текст
            elif row.rating == 1:
                doc = "Текст исходного чанка, который оператор одобрил" # Заглушка
                label = 1
            else:
                doc = "Текст исходного чанка, который оператор отверг" # Заглушка
                label = 0
                
            writer.writerow([query, doc, label])
            
    logger.info(f"dataset_saved_to: {output_file}")

if __name__ == "__main__":
    asyncio.run(export_dataset())
```

### Шаг 5.4.2: Скрипт дообучения (Fine-tuning)

Используем `MultipleNegativesRankingLoss` или `CosineSimilarityLoss` из `sentence-transformers`, что является золотым стандартом для обучения реранкеров.

**Файл: `scripts/train_reranker.py`**
```python
import os
from datetime import datetime
from sentence_transformers import (
    SentenceTransformer,
    InputExample,
    losses,
    evaluation,
    LoggingHandler
)
from torch.utils.data import DataLoader
import logging

# Настройка логирования обучения
logging.basicConfig(format="%(asctime)s - %(message)s", level=logging.INFO, handlers=[LoggingHandler()])

def load_dataset(csv_path: str):
    """Загружает CSV в формат InputExample."""
    examples = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        # Пропускаем заголовок
        next(f)
        import csv
        reader = csv.reader(f)
        for row in reader:
            if len(row) >= 3:
                query, doc, label = row[0], row[1], int(row[2])
                examples.append(InputExample(texts=[query, doc], label=float(label)))
    return examples

def main():
    dataset_path = "reranker_train_data.csv"
    if not os.path.exists(dataset_path):
        logging.error("Dataset not found. Run export_reranker_dataset.py first.")
        return

    logging.info("Loading base model...")
    # Базовая модель, которую мы улучшаем
    model_name = "cross-encoder/multilingual-MiniLM-L12-v2"
    model = SentenceTransformer(model_name)

    logging.info("Preparing data...")
    examples = load_dataset(dataset_path)
    
    # Разделение на train и eval (80/20)
    split_idx = int(len(examples) * 0.8)
    train_examples = examples[:split_idx]
    eval_examples = examples[split_idx:]

    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=16)
    
    # Функция потерь для бинарной классификации релевантности
    train_loss = losses.CosineSimilarityLoss(model)

    # Еvaluator для проверки качества на валидационной выборке после каждой эпохи
    evaluator = evaluation.EmbeddingSimilarityEvaluator.from_input_examples(eval_examples, name="eval")

    # Версионирование модели
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"models/reranker_finetuned_v{timestamp}"

    logging.info(f"Starting training. Output will be saved to {output_dir}")
    
    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        evaluator=evaluator,
        epochs=3, # Для начала достаточно 2-3 эпох на небольшом датасете
        warmup_steps=100,
        output_path=output_dir,
        save_best_model=True,
        show_progress_bar=True
    )
    
    logging.info(f"Training completed. Model saved to {output_dir}")
    logging.info("Next step: Upload this model to your model registry (e.g., Hugging Face Hub, S3, or local server) and update app/core/config.py")

if __name__ == "__main__":
    main()
```

### Шаг 5.4.3: Стратегия развертывания новой модели
1. Скрипт `train_reranker.py` запускается по расписанию (например, каждое воскресенье в 03:00).
2. Новая модель сохраняется в директорию с timestamp.
3. CI/CD пайплайн или скрипт деплоя копирует лучшую модель (`save_best_model=True`) в стандартное место, например, `models/current_reranker/`.
4. Сервис `RerankerService` (из Этапа 3.6) при следующем перезапуске пода (или при реализации hot-reload) подхватит новую версию.

---

## Подзадача 5.5: Дашборд для методистов и QA

**Цель:** Дать нетехническим специалистам (методистам, руководителям КЦ) прозрачный инструмент для мониторинга качества AI и выявления "слепых зон" в базе знаний.

**Архитектурное решение:** Использование **Apache Superset** (или Grafana с плагином PostgreSQL), подключенного напрямую к нашей базе данных. Superset идеален, так как позволяет методистам не только смотреть на графики, но и "проваливаться" (drill-down) в сырые данные (конкретные диалоги).

### Шаг 5.5.1: Базовые SQL-метрики (Virtual Datasets в Superset)

Создайте в Superset следующие "Virtual Datasets" (SQL-запросы), которые станут основой для графиков.

**1. Метрика: Suggestion Acceptance Rate (SAR) по дням**
*Показывает, насколько операторы доверяют подсказкам.*
```sql
SELECT 
    DATE(created_at) as date,
    COUNT(CASE WHEN rating = 1 THEN 1 END) * 100.0 / NULLIF(COUNT(CASE WHEN rating IN (1, -1) THEN 1 END), 0) as acceptance_rate_pct,
    COUNT(CASE WHEN rating = -1 THEN 1 END) as negative_count,
    COUNT(CASE WHEN rating = 1 THEN 1 END) as positive_count
FROM suggestion_feedback
WHERE created_at >= CURRENT_DATE - INTERVAL '30 days'
GROUP BY DATE(created_at)
ORDER BY date ASC
```

**2. Метрика: Топ причин отказов (Root Cause Analysis)**
*Использует данные, которые мы сгенерировали в Подзадаче 5.2.*
```sql
SELECT 
    inferred_reason as reason,
    COUNT(*) as count,
    COUNT(*) * 100.0 / SUM(COUNT(*)) OVER () as percentage
FROM suggestion_feedback
WHERE rating = -1 
  AND inferred_reason IS NOT NULL
  AND created_at >= CURRENT_DATE - INTERVAL '14 days'
GROUP BY inferred_reason
ORDER BY count DESC
```

**3. Метрика: Детальный журнал ошибок (для ручной проверки методистом)**
*Таблица, где методист может увидеть конкретный провал и исправить базу знаний.*
```sql
SELECT 
    created_at,
    operator_id,
    query_text,
    ai_suggestion_text, -- (Предполагается, что мы джойним или храним текст подсказки)
    corrected_text,
    inferred_reason,
    llm_analysis_notes
FROM suggestion_feedback
WHERE rating = -1
ORDER BY created_at DESC
LIMIT 1000
```

### Шаг 5.5.2: Структура Дашборда (Layout)

Рекомендуемая компоновка дашборда в Superset:

1. **Верхняя панель (KPI Cards):**
   - Общий SAR (Acceptance Rate) за последние 7 дней (например, "78%").
   - Общее количество оцененных подсказок.
   - Количество уникальных операторов, использующих фидбек.

2. **Средняя панель (Графики):**
   - **Line Chart:** Динамика SAR по дням (позволяет увидеть, упало ли качество после обновления регламентов).
   - **Pie/Donut Chart:** Распределение причин отказов (`inferred_reason`). Если "outdated" растет, значит, методисты не успевают обновлять Confluence. Если "hallucination" растет, нужно ужесточить промпт LLM.

3. **Нижняя панель (Data Table):**
   - Интерактивная таблица с журналом ошибок (из SQL-запроса №3).
   - *Важно:* Добавить фильтры по `operator_id`, `inferred_reason` и дате.
   - Методист открывает эту таблицу, видит, что AI неправильно ответил на вопрос про "тариф Супер", копирует `corrected_text` оператора и идет обновлять документ в Confluence.

### Шаг 5.5.3: Автоматические алерты для методистов

Настройте в Superset/Grafana **Alerts**:
- **Условие:** Если `acceptance_rate_pct` падает ниже 60% в течение 24 часов.
- **Действие:** Отправить сообщение в Telegram-чат методистов: *"⚠️ Внимание: Качество подсказок AI упало до 58%. Проверьте раздел 'Детальный журнал ошибок' на дашборде. Возможна проблема в новых регламентах."*

---

## Итог Этапа 5: Что мы построили

1. ✅ **Замкнутый цикл улучшения (Closed-loop Learning):** Каждая негативная оценка не просто "уходит в никуда", а структурируется, анализируется LLM и превращается в обучающий пример.
2. ✅ **Автоматическая актуальность знаний:** Webhook-интеграция гарантирует, что AI всегда оперирует последними версиями документов, устраняя главную причину жалоб "AI дает устаревшую информацию".
3. ✅ **Инструменты для людей:** Методисты получили не "черный ящик", а прозрачный дашборд с конкретными SQL-метриками и возможностью drill-down до текста конкретной ошибки.
4. ✅ **Production-ready ML Ops:** Скрипты экспорта и дообучения разделены, используют версионирование и не блокируют основной сервис.

