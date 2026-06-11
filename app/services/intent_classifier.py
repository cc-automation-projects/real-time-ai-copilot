import asyncio
import re

from transformers import Pipeline, pipeline

from app.core.logger import logger
from app.models.nlu import IntentType


class HybridIntentClassifier:

    def __init__(self):
        self._zero_shot_pipeline: Pipeline | None = None

        self.candidate_labels = [
            "жалоба на проблему",
            "техническая неисправность",
            "запрос действия или услуги",
            "возражение или сомнение",
            "информационный вопрос",
            "приветствие или прощание",
            "нейтральная реплика или другое"
        ]

        self.label_to_enum = {
            "жалоба на проблему": IntentType.COMPLAINT,
            "техническая неисправность": IntentType.TECHNICAL_ISSUE,
            "запрос действия или услуги": IntentType.REQUEST,
            "возражение или сомнение": IntentType.OBJECTION,
            "информационный вопрос": IntentType.QUESTION,
            "приветствие или прощание": IntentType.GREETING,
            "нейтральная реплика или другое": IntentType.OTHER
        }

        self.heuristic_patterns = {
            IntentType.GREETING: re.compile(r'\b(здравствуйте|добрый\s+(день|утро|вечер)|привет|алло)\b', re.IGNORECASE),
            IntentType.TECHNICAL_ISSUE: re.compile(r'\b(не\s+работает|сломал|ошибка|сбой|завис|пропал\s+интернет|нет\s+связи)\b', re.IGNORECASE),
            IntentType.REQUEST: re.compile(r'\b(хочу\s+(подключить|вернуть|отменить|оформить)|давайте\s+(подключим|вернем))\b', re.IGNORECASE),
            IntentType.OBJECTION: re.compile(r'\b(дорого|подумаю|не\s+готов|нет\s+денег|слишком\s+высокая\s+цена)\b', re.IGNORECASE)
        }

        logger.info("hybrid_intent_classifier_initialized")

    @property
    def zero_shot_pipeline(self) -> Pipeline:
        if self._zero_shot_pipeline is None:
            logger.info("loading_zero_shot_intent_model (mDeBERTa-v3)...")
            self._zero_shot_pipeline = pipeline(
                "zero-shot-classification",
                model="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
                device=-1
            )
            logger.info("zero_shot_intent_model_loaded_successfully")
        return self._zero_shot_pipeline

    def _check_heuristics(self, text: str) -> IntentType | None:
        for intent, pattern in self.heuristic_patterns.items():
            if pattern.search(text):
                return intent
        return None

    async def classify(self, text: str) -> tuple[IntentType, float]:
        if not text or len(text.strip()) < 3:
            return IntentType.OTHER, 0.0

        heuristic_intent = self._check_heuristics(text)
        if heuristic_intent:
            return heuristic_intent, 0.95

        def _run_classification():
            try:
                result = self.zero_shot_pipeline(
                    text,
                    candidate_labels=self.candidate_labels,
                    multi_label=False
                )
                best_label = result['labels'][0]
                confidence = float(result['scores'][0])
                return self.label_to_enum.get(best_label, IntentType.OTHER), confidence
            except Exception as e:
                logger.error("zero_shot_classification_failed", error=str(e))
                return IntentType.OTHER, 0.0

        intent, confidence = await asyncio.to_thread(_run_classification)

        if confidence < 0.4:
            return IntentType.OTHER, confidence

        return intent, confidence

intent_classifier = HybridIntentClassifier()
