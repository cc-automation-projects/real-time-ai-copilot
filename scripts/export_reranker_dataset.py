import asyncio
import csv
from datetime import datetime, timedelta
from sqlalchemy import select, and_
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from app.core.config import settings
from app.db.models import SuggestionFeedbackDB
from app.core.logger import setup_logger, logger

engine = create_async_engine(str(settings.database_url), echo=False)

async def export_dataset(days_back: int = 14, output_file: str = "reranker_train_data.csv"):
    setup_logger()
    logger.info("starting_dataset_export")

    cutoff_date = datetime.utcnow() - timedelta(days=days_back)

    async with AsyncSession(engine) as session:
        stmt = select(SuggestionFeedbackDB).where(
            and_(
                SuggestionFeedbackDB.created_at >= cutoff_date,
                SuggestionFeedbackDB.rating.in_([1, -1])
            )
        )
        result = await session.execute(stmt)
        records = result.scalars().all()

    logger.info(f"exported {len(records)} feedback records")

    with open(output_file, mode='w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['query', 'doc', 'label'])

        for row in records:
            query = "Текст запроса клиента"

            if row.rating == -1 and row.corrected_text:
                doc = row.corrected_text
                label = 1
            elif row.rating == 1:
                doc = "Текст исходного чанка, который оператор одобрил"
                label = 1
            else:
                doc = "Текст исходного чанка, который оператор отверг"
                label = 0

            writer.writerow([query, doc, label])

    logger.info(f"dataset_saved_to: {output_file}")
    await engine.dispose()

if __name__ == "__main__":
    asyncio.run(export_dataset())
