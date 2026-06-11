from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class DocumentType(str, Enum):
    REGULATION = "regulation"
    FAQ = "faq"
    SCRIPT = "script"
    PRODUCT_CARD = "product_card"

class KnowledgeChunkPayload(BaseModel):
    document_id: str
    document_title: str
    document_type: DocumentType
    chunk_text: str
    source_url: str | None = None
    last_updated: datetime = Field(default_factory=datetime.utcnow)
    audience: str = Field(default="all")

    class Config:
        use_enum_values = True
