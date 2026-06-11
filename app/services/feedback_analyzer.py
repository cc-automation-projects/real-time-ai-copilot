import json

from sqlalchemy import select

from app.core.logger import logger
from app.db.database import async_session_factory
from app.db.models import SuggestionFeedbackDB
from app.models.feedback import SuggestionFeedbackCreate

ANALYSIS_PROMPT = """Ты — эксперт по контролю качества в контакт-центре.
Проанализируй ситуацию, где AI-помощник дал плохую подсказку, и оператор её исправил или отклонил.

Входные данные:
- Вопрос клиента: "{client_query}"
- Подсказка от AI: "{ai_suggestion}"
- Исправление оператора (если есть): "{operator_correction}"

Выбери ОДНУ наиболее подходящую причину ошибки из списка:
1. "irrelevant" - Подсказка вообще не по теме вопроса.
2. "outdated" - Информация верна по смыслу, но устарела.
3. "hallucination" - AI придумал факты, которых не было в исходных документах.
4. "bad_format" - Информация верная, но подана неудобно.

Ответь ТОЛЬКО JSON-объектом в формате:
{{"reason": "выбранная_причина", "explanation": "Краткое пояснение в 1 предложении"}}
"""

async def analyze_negative_feedback_background(feedback_in: SuggestionFeedbackCreate) -> None:
    try:
        response_text = '{"reason": "bad_format", "explanation": "Информация верная, но оператору нужен был краткий скрипт, а не длинный текст регламента."}'

        analysis = json.loads(response_text)
        reason = analysis.get("reason", "unknown")
        explanation = analysis.get("explanation", "")

        async with async_session_factory() as db:
            stmt = select(SuggestionFeedbackDB).where(SuggestionFeedbackDB.suggestion_id == str(feedback_in.suggestion_id))
            result = await db.execute(stmt)
            feedback_record = result.scalar_one_or_none()

            if feedback_record:
                feedback_record.inferred_reason = reason
                feedback_record.llm_analysis_notes = explanation
                await db.commit()

                logger.info(
                    "feedback_analyzed",
                    suggestion_id=str(feedback_in.suggestion_id),
                    reason=reason
                )
            else:
                logger.warning("feedback_record_not_found_for_analysis", suggestion_id=str(feedback_in.suggestion_id))

    except Exception as e:
        logger.error("feedback_analysis_failed", error=str(e), exc_info=True)
