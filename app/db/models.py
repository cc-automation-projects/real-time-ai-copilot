from datetime import datetime

from sqlalchemy import Column, DateTime, Integer, String, Text

from app.db.database import Base


class SuggestionFeedbackDB(Base):
    __tablename__ = "suggestion_feedback"

    id = Column(Integer, primary_key=True, index=True)
    feedback_uuid = Column(String, unique=True, index=True, nullable=False)

    session_id = Column(String, index=True, nullable=False)
    operator_id = Column(String, index=True, nullable=False)
    call_id = Column(String, index=True, nullable=False)
    suggestion_id = Column(String, index=True, nullable=False)

    rating = Column(Integer, nullable=False)
    action_taken = Column(String, nullable=True)
    corrected_text = Column(Text, nullable=True)

    inferred_reason = Column(String, nullable=True)
    llm_analysis_notes = Column(Text, nullable=True)

    time_to_action_ms = Column(Integer, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
