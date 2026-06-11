from fastapi import APIRouter, Request

from app.core.logger import logger
from app.core.metrics import Counter
from app.integrations.pbx.asterisk_webhook import pbx_adapter
from app.models.pbx import PBXCallEvent

PBX_WEBHOOKS_RECEIVED = Counter(
    "copilot_pbx_webhooks_received_total",
    "Общее количество вебхуков, полученных от АТС",
    ["event_type", "status"]
)

router = APIRouter(prefix="/api/v1/webhooks/pbx", tags=["pbx"])

@router.post("/call_event", status_code=204)
async def handle_pbx_webhook(request: Request):
    try:
        payload = await request.json()

        event = PBXCallEvent(
            event_type=payload.get("event", "unknown"),
            call_id=payload.get("uniqueid", payload.get("call_id")),
            direction=payload.get("direction", "inbound"),
            status=payload.get("status", "ringing"),
            caller_number=payload.get("caller_id_num"),
            callee_number=payload.get("callee_id_num"),
            queue_name=payload.get("queue"),
            operator_extension=payload.get("extension"),
            raw_payload=payload
        )

        PBX_WEBHOOKS_RECEIVED.labels(event_type=event.event_type, status=event.status).inc()

        metadata = await pbx_adapter.process_call_event(event)

        if metadata:
            logger.info("pbx_metadata_ready_for_session", call_id=metadata.call_id)

        return None

    except Exception as e:
        logger.error("pbx_webhook_processing_error", error=str(e), exc_info=True)
        return None
