import asyncio
import re

from transformers import Pipeline, pipeline

from app.core.logger import logger
from app.models.nlu import ExtractedEntity, NLUResult


class HybridNERService:

    def __init__(self):
        self._ner_pipeline: Pipeline | None = None

        self.regex_patterns = {
            "ERROR_CODE": re.compile(r'\b(?:ошибка|код)\s*(\d{3,4})\b', re.IGNORECASE),
            "AMOUNT": re.compile(r'\b(\d+(?:\s*\d{3})*(?:\.\d+)?)\s*(?:руб|₽|rub|коп)\b', re.IGNORECASE),
            "PHONE_RU": re.compile(r'\b(?:\+7|8)[\s\-]?\(?\d{3}\)?[\s\-]?\d{3}[\s\-]?\d{2}[\s\-]?\d{2}\b'),
            "DATE": re.compile(r'\b(\d{1,2})\s*(?:числа|месяца|дня)\s+(\d{1,2})\b', re.IGNORECASE)
        }
        logger.info("hybrid_ner_service_initialized_with_regex")

    @property
    def ner_pipeline(self) -> Pipeline:
        if self._ner_pipeline is None:
            logger.info("loading_multilingual_ner_model...")
            self._ner_pipeline = pipeline(
                "ner",
                model="Babelscape/wikineural-multilingual-ner",
                aggregation_strategy="simple",
                device=-1
            )
            logger.info("multilingual_ner_model_loaded_successfully")
        return self._ner_pipeline

    def _extract_regex_entities(self, text: str) -> list[ExtractedEntity]:
        entities = []
        for entity_type, pattern in self.regex_patterns.items():
            for match in pattern.finditer(text):
                entities.append(ExtractedEntity(
                    entity_type=entity_type,
                    value=match.group(0).strip(),
                    confidence=1.0,
                    start_char=match.start(),
                    end_char=match.end()
                ))
        return entities

    async def _extract_ml_entities(self, text: str) -> list[ExtractedEntity]:
        def _run_pipeline():
            try:
                results = self.ner_pipeline(text)
                entities = []
                for res in results:
                    entity_type = res['entity_group']
                    if entity_type in ['ORG', 'MISC', 'PRODUCT']:
                        entities.append(ExtractedEntity(
                            entity_type=entity_type,
                            value=res['word'],
                            confidence=float(res['score']),
                            start_char=res['start'],
                            end_char=res['end']
                        ))
                return entities
            except Exception as e:
                logger.error("ml_ner_extraction_failed", error=str(e))
                return []

        return await asyncio.to_thread(_run_pipeline)

    async def extract(self, text: str) -> NLUResult:
        if not text or len(text.strip()) < 3:
            return NLUResult(text=text, entities=[])

        entities = self._extract_regex_entities(text)
        extracted_values = {e.value.lower() for e in entities}

        if len(text) > 15:
            ml_entities = await self._extract_ml_entities(text)

            for ml_ent in ml_entities:
                if ml_ent.value.lower() not in extracted_values and ml_ent.confidence > 0.6:
                    entities.append(ml_ent)
                    extracted_values.add(ml_ent.value.lower())

        entities.sort(key=lambda x: x.start_char if x.start_char is not None else 0)

        return NLUResult(
            text=text,
            entities=entities
        )

ner_service = HybridNERService()
