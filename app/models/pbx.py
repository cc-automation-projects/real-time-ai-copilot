from datetime import datetime
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class CallDirection(str, Enum):
    INBOUND = "inbound"
    OUTBOUND = "outbound"
    INTERNAL = "internal"

class CallStatus(str, Enum):
    RINGING = "ringing"
    ANSWERED = "answered"
    COMPLETED = "completed"
    FAILED = "failed"
    BUSY = "busy"

class PBXCallEvent(BaseModel):
    event_type: str = Field(..., description="Тип события: call_started, call_ended, etc.")
    call_id: str = Field(..., description="Уникальный идентификатор звонка в АТС")
    direction: CallDirection
    status: CallStatus

    caller_number: str | None = Field(None, description="Номер инициатора")
    callee_number: str | None = Field(None, description="Номер получателя")

    queue_name: str | None = Field(None, description="Название очереди (если применимо)")
    operator_extension: str | None = Field(None, description="Внутренний номер оператора")

    timestamp: datetime = Field(default_factory=datetime.utcnow)

    raw_payload: dict | None = Field(default=None, exclude=True)

    model_config = ConfigDict(use_enum_values=True)
