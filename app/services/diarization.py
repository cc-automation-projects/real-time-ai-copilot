import re

from app.core.logger import logger
from app.models.session import CopilotSession, SpeakerRole


class DiarizationService:

    def __init__(self):
        self.operator_greeting_patterns = [
            r"компания\s+\w+",
            r"добрый\s+день|доброе\s+утро|здравствуйте",
            r"чем\s+могу\s+помочь",
            r"ваш\s+менеджер"
        ]
        logger.info("diarization_service_initialized")

    def identify_speaker(
        self,
        session: CopilotSession,
        recognized_text: str,
        is_first_turn: bool = False
    ) -> SpeakerRole:
        metadata = session.call_metadata
        recent_turns = session.dialog_turns[-3:] if session.dialog_turns else []

        if metadata:
            if metadata.operator_extension and metadata.operator_extension.isdigit():
                if is_first_turn and self._is_operator_greeting(recognized_text):
                    return SpeakerRole.OPERATOR

        if len(recent_turns) >= 2:
            last_two_roles = [t.role for t in recent_turns[-2:]]
            if last_two_roles == [SpeakerRole.OPERATOR, SpeakerRole.OPERATOR]:
                return SpeakerRole.CLIENT

            if last_two_roles == [SpeakerRole.CLIENT, SpeakerRole.CLIENT]:
                if len(recognized_text.split()) < 10 and self._is_operator_acknowledgment(recognized_text):
                    return SpeakerRole.OPERATOR

        return SpeakerRole.CLIENT

    def _is_operator_greeting(self, text: str) -> bool:
        text_lower = text.lower()
        for pattern in self.operator_greeting_patterns:
            if re.search(pattern, text_lower):
                return True
        return False

    def _is_operator_acknowledgment(self, text: str) -> bool:
        text_lower = text.lower()
        acknowledgments = ["да", "хорошо", "понял", "секунду", "сейчас проверю", "уточняю"]
        return any(word in text_lower for word in acknowledgments)

diarization_service = DiarizationService()
