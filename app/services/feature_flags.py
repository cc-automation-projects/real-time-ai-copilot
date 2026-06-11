import hashlib

import redis.asyncio as redis

from app.core.config import settings


class FeatureFlagService:
    def __init__(self):
        self.redis = redis.from_url(str(settings.redis_url), decode_responses=True)

    async def is_enabled(self, flag_name: str, operator_id: str | None = None, queue_name: str | None = None) -> bool:
        global_state = await self.redis.get(f"flag:{flag_name}:global")
        if global_state == "off":
            return False
        if global_state == "on":
            return True

        if queue_name:
            allowed_queues = await self.redis.smembers(f"flag:{flag_name}:queues")
            if queue_name in allowed_queues:
                return True

        rollout_percentage = await self.redis.get(f"flag:{flag_name}:rollout_pct")
        if rollout_percentage and operator_id:
            pct = int(rollout_percentage)
            hash_val = int(hashlib.md5(operator_id.encode()).hexdigest(), 16) % 100
            return hash_val < pct

        return False

feature_flags = FeatureFlagService()
