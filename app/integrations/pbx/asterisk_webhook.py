
from app.core.logger import logger
from app.integrations.pbx.base import BasePBXAdapter
from app.models.pbx import CallDirection, CallStatus, PBXCallEvent
from app.models.session import CallMetadata


class AsteriskWebhookAdapter(BasePBXAdapter):

    def __init__(self):
        self._extension_cache = {
            "1001": "op_999",
            "1002": "op_888"
        }
        logger.info("asterisk_webhook_adapter_initialized")

    async def get_operator_id_by_extension(self, extension: str) -> str | None:
        return self._extension_cache.get(extension)

    async def process_call_event(self, event: PBXCallEvent) -> CallMetadata | None:
        logger.info(
            "pbx_event_received",
            event_type=event.event_type,
            call_id=event.call_id,
            status=event.status.value
        )

        if event.event_type == "call_started" and event.status == CallStatus.ANSWERED:
            operator_id = await self.get_operator_id_by_extension(event.operator_extension or "")

            if not operator_id:
                logger.warning(
                    "operator_not_found_in_crm",
                    extension=event.operator_extension,
                    call_id=event.call_id
                )
                operator_id = f"temp_{event.operator_extension}"

            return CallMetadata(
                call_id=event.call_id,
                queue_name=event.queue_name,
                client_phone=event.caller_number if event.direction == CallDirection.INBOUND else event.callee_number
            )

        elif event.event_type == "call_ended":
            logger.info("call_ended_event", call_id=event.call_id, duration="N/A")

        return None

pbx_adapter = AsteriskWebhookAdapter()
