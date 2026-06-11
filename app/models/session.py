from datetime import datetime
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


class SpeakerRole(str, Enum):
    CLIENT = "client"
    OPERATOR = "operator"
    SYSTEM = "system"

class CallMetadata(BaseModel):
    call_id: str
    queue_name: str | None = None
    client_phone: str | None = None

    operator_extension: str | None = None
    operator_phone: str | None = None

    started_at: datetime = Field(default_factory=datetime.utcnow)

class BitrixContext(BaseModel):
    contact_id: str | None = None
    contact_name: str | None = None
    contact_tags: list[str] = Field(default_factory=list)

    deal_id: str | None = None
    deal_title: str | None = None
    deal_stage: str | None = None
    deal_responsible_name: str | None = None

    is_vip: bool = False
    has_active_issues: bool = False

    last_activity_date: str | None = None

    model_config = ConfigDict(use_enum_values=True)

class DialogTurn(BaseModel):
    sequence_number: int
    role: SpeakerRole
    text: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)

    intent: str | None = None
    entities: dict[str, Any] = Field(default_factory=dict)
    confidence: float = 1.0

class CopilotSession(BaseModel):
    session_id: str = Field(default_factory=lambda: str(uuid4()))
    operator_id: str
    created_at: datetime = Field(default_factory=datetime.utcnow)
    last_activity_at: datetime = Field(default_factory=datetime.utcnow)

    is_active: bool = True

    call_metadata: CallMetadata | None = None
    bitrix_context: BitrixContext | None = None

    dialog_turns: list[DialogTurn] = Field(default_factory=list, max_length=20)
    suggestions_history: list[str] = Field(default_factory=list, max_length=50)
    feedback_history: list[dict] = Field(default_factory=list)

    total_turns: int = 0
    suggestions_shown: int = 0

    model_config = ConfigDict(use_enum_values=True)

    def add_turn(self, turn: DialogTurn) -> None:
        self.dialog_turns.append(turn)
        self.total_turns += 1
        self.last_activity_at = datetime.utcnow()

        if len(self.dialog_turns) > 20:
            self.dialog_turns = self.dialog_turns[-20:]

    def add_suggestion_id(self, suggestion_id: str) -> None:
        self.suggestions_history.append(suggestion_id)
        self.suggestions_shown += 1
        self.last_activity_at = datetime.utcnow()

        if len(self.suggestions_history) > 50:
            self.suggestions_history = self.suggestions_history[-50:]

    def get_recent_client_turns(self, n: int = 3) -> list[DialogTurn]:
        return [t for t in self.dialog_turns if t.role == SpeakerRole.CLIENT][-n:]
