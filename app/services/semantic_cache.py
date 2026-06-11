import asyncio
import hashlib
import json

import numpy as np
import redis.asyncio as redis

from app.core.config import settings
from app.core.logger import logger


class SemanticCacheService:
    def __init__(self):
        self.redis = redis.from_url(
            str(settings.redis_url),
            decode_responses=True,
            socket_timeout=1.0
        )
        self.cache_key_prefix = "copilot:cache:exact:"
        self.recent_embeddings_key = "copilot:cache:recent_embeddings"
        logger.info("semantic_cache_service_initialized")

    def _normalize_and_hash(self, text: str) -> str:
        normalized = " ".join(text.lower().split())
        return hashlib.sha256(normalized.encode('utf-8')).hexdigest()

    async def get_cached_answer(self, query_text: str, query_embedding: list[float]) -> str | None:
        if not settings.enable_rag_cache:
            return None

        query_hash = self._normalize_and_hash(query_text)
        cached = await self.redis.get(f"{self.cache_key_prefix}{query_hash}")
        if cached:
            logger.info("cache_hit_exact", query_preview=query_text[:30])
            return cached

        recent_cached = await self.redis.lrange(self.recent_embeddings_key, 0, settings.max_cached_queries_per_session - 1)

        if recent_cached:
            def check_similarity():
                query_vec = np.array(query_embedding)
                for item_str in recent_cached:
                    item = json.loads(item_str)
                    cached_vec = np.array(item["embedding"])
                    similarity = float(np.dot(query_vec, cached_vec) / (np.linalg.norm(query_vec) * np.linalg.norm(cached_vec)))
                    if similarity >= settings.semantic_cache_threshold:
                        return item["answer"]
                return None

            semantic_answer = await asyncio.to_thread(check_similarity)
            if semantic_answer:
                logger.info("cache_hit_semantic", similarity=f">={settings.semantic_cache_threshold}", query_preview=query_text[:30])
                return semantic_answer

        return None

    async def save_to_cache(self, query_text: str, query_embedding: list[float], answer: str) -> None:
        if not settings.enable_rag_cache or not answer:
            return

        query_hash = self._normalize_and_hash(query_text)

        await self.redis.setex(
            f"{self.cache_key_prefix}{query_hash}",
            settings.cache_ttl_seconds,
            answer
        )

        cache_item = {
            "hash": query_hash,
            "embedding": query_embedding,
            "answer": answer,
            "timestamp": asyncio.get_event_loop().time()
        }

        pipe = self.redis.pipeline()
        pipe.lpush(self.recent_embeddings_key, json.dumps(cache_item))
        pipe.ltrim(self.recent_embeddings_key, 0, settings.max_cached_queries_per_session - 1)
        await pipe.execute()

        logger.debug("cache_saved", query_preview=query_text[:30])

semantic_cache = SemanticCacheService()
