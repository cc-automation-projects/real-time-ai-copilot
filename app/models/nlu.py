from enum import Enum

from pydantic import BaseModel, Field


class ExtractedEntity(BaseModel):
    entity_type: str
    value: str
    confidence: float = 1.0
    start_char: int | None = None
    end_char: int | None = None

class IntentType(str, Enum):
    GREETING = "greeting"
    COMPLAINT = "complaint"
    TECHNICAL_ISSUE = "tech_issue"
    REQUEST = "request"
    OBJECTION = "objection"
    QUESTION = "question"
    OTHER = "other"

class NLUResult(BaseModel):
    text: str
    entities: list[ExtractedEntity] = Field(default_factory=list)
    intent: IntentType = IntentType.OTHER
    intent_confidence: float = 0.0
    is_client_speech: bool = True
