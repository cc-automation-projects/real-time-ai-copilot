from abc import ABC, abstractmethod

from app.models.pbx import PBXCallEvent
from app.models.session import CallMetadata


class BasePBXAdapter(ABC):

    @abstractmethod
    async def process_call_event(self, event: PBXCallEvent) -> CallMetadata | None:
        pass

    @abstractmethod
    async def get_operator_id_by_extension(self, extension: str) -> str | None:
        pass
