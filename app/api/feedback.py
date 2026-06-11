from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logger import logger
from app.db.database import get_db
from app.models.feedback import SuggestionFeedbackCreate
from app.services.feedback_service import feedback_service

router = APIRouter(prefix="/api/v1/feedback", tags=["feedback"])

@router.post("/submit", status_code=201)
async def submit_feedback(
    feedback_in: SuggestionFeedbackCreate,
    db: AsyncSession = Depends(get_db)  # noqa: B008
):
    try:
        await feedback_service.save_feedback(db, feedback_in)

        if feedback_in.rating.value == -1:
            import asyncio

            from app.services.feedback_analyzer import analyze_negative_feedback_background
            asyncio.create_task(analyze_negative_feedback_background(feedback_in))  # noqa: RUF006

        return {"status": "success", "message": "Feedback recorded"}

    except Exception as e:
        logger.error("feedback_submission_error", error=str(e), exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error while saving feedback") from e
