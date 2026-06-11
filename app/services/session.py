
import redis.asyncio as redis

from app.core.config import settings
from app.core.logger import logger
from app.core.utils.performance import measure_latency
from app.models.session import BitrixContext, CallMetadata, CopilotSession


class SessionManager:
    def __init__(self):
        self.redis = redis.from_url(
            str(settings.redis_url),
            decode_responses=True,
            socket_timeout=2.0,
            socket_connect_timeout=2.0,
            retry_on_timeout=True,
        )
        self.ttl_seconds = 7200
        self.key_prefix = "copilot:session:"
        logger.info("session_manager_initialized")

    async def create_session(
        self,
        operator_id: str,
        call_metadata: CallMetadata
    ) -> CopilotSession:
        session = CopilotSession(
            operator_id=operator_id,
            call_metadata=call_metadata
        )
        await self._save(session)
        logger.info("session_created", session_id=session.session_id, operator_id=operator_id)
        return session

    @measure_latency(stage_name="redis_get", metric_type="redis")
    async def get_session(self, session_id: str) -> CopilotSession | None:
        key = f"{self.key_prefix}{session_id}"
        try:
            data = await self.redis.get(key)
            if not data:
                logger.warning("session_not_found", session_id=session_id)
                return None

            session = CopilotSession.model_validate_json(data)

            await self.redis.expire(key, self.ttl_seconds)
            return session
        except redis.RedisError as e:
            logger.error("redis_get_error", session_id=session_id, error=str(e))
            return None
        except Exception as e:
            logger.error("session_parse_error", session_id=session_id, error=str(e))
            return None

    async def update_session(self, session: CopilotSession) -> None:
        session.last_activity_at = session.last_activity_at
        await self._save(session)

    @measure_latency(stage_name="redis_setex", metric_type="redis")
    async def _save(self, session: CopilotSession) -> None:
        key = f"{self.key_prefix}{session.session_id}"
        try:
            await self.redis.setex(
                key,
                self.ttl_seconds,
                session.model_dump_json()
            )
        except redis.RedisError as e:
            logger.error("redis_save_error", session_id=session.session_id, error=str(e))
            raise

    async def update_bitrix_context(
        self,
        session_id: str,
        context: BitrixContext
    ) -> CopilotSession | None:
        session = await self.get_session(session_id)
        if session:
            session.bitrix_context = context
            await self.update_session(session)
        return session

    async def record_feedback(
        self,
        session_id: str,
        suggestion_id: str,
        rating: int,
        corrected_text: str | None = None,
        action_taken: str | None = None
    ) -> None:
        session = await self.get_session(session_id)
        if not session:
            logger.warning("feedback_session_not_found", session_id=session_id)
            return

        feedback_entry = {
            "suggestion_id": suggestion_id,
            "rating": rating,
            "corrected_text": corrected_text,
            "action_taken": action_taken
        }
        session.feedback_history.append(feedback_entry)
        if len(session.feedback_history) > 200:
            session.feedback_history = session.feedback_history[-200:]

        await self.update_session(session)
        logger.info("feedback_recorded", session_id=session_id, suggestion_id=suggestion_id, rating=rating)

    async def delete_session(self, session_id: str) -> None:
        key = f"{self.key_prefix}{session_id}"
        try:
            session = await self.get_session(session_id)
            if session:
                session.is_active = False
                await self._save(session)

            await self.redis.delete(key)
            logger.info("session_deleted", session_id=session_id)
        except redis.RedisError as e:
            logger.error("redis_delete_error", session_id=session_id, error=str(e))

session_manager = SessionManager()
