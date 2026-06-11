from enum import Enum
from uuid import UUID

from pydantic import BaseModel, Field


class FeedbackRating(int, Enum):
    POSITIVE = 1
    NEUTRAL = 0
    NEGATIVE = -1

class FeedbackAction(str, Enum):
    COPIED = "copied"
    SPOKEN = "spoken"
    IGNORED = "ignored"
    EDITED = "edited"

class SuggestionFeedbackCreate(BaseModel):
    suggestion_id: UUID
    session_id: str
    operator_id: str
    call_id: str

    rating: FeedbackRating
    action_taken: FeedbackAction | None = None
    corrected_text: str | None = Field(None, max_length=2000)

    time_to_action_ms: int | None = None

class FeedbackReason(str, Enum):
    IRRELEVANT = "irrelevant"
    OUTDATED = "outdated"
    HALLUCINATION = "hallucination"
    BAD_FORMAT = "bad_format"
    UNKNOWN = "unknown"
