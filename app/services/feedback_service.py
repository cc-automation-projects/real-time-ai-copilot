from uuid import uuid4

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logger import logger
from app.db.models import SuggestionFeedbackDB
from app.models.feedback import FeedbackReason, SuggestionFeedbackCreate


class FeedbackService:
    async def save_feedback(self, db: AsyncSession, feedback_in: SuggestionFeedbackCreate) -> None:
        db_feedback = SuggestionFeedbackDB(
            feedback_uuid=str(uuid4()),
            session_id=feedback_in.session_id,
            operator_id=feedback_in.operator_id,
            call_id=feedback_in.call_id,
            suggestion_id=str(feedback_in.suggestion_id),
            rating=feedback_in.rating.value,
            action_taken=feedback_in.action_taken.value if feedback_in.action_taken else None,
            corrected_text=feedback_in.corrected_text,
            time_to_action_ms=feedback_in.time_to_action_ms,
            inferred_reason=FeedbackReason.UNKNOWN.value
        )

        db.add(db_feedback)
        await db.commit()
        await db.refresh(db_feedback)

        logger.info(
            "feedback_saved",
            suggestion_id=str(feedback_in.suggestion_id),
            rating=feedback_in.rating.value,
            action=feedback_in.action_taken.value if feedback_in.action_taken else "none"
        )

feedback_service = FeedbackService()
