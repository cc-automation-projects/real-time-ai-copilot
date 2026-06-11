from fastapi import APIRouter, Header, HTTPException, Request

from app.core.config import settings
from app.core.logger import logger
from app.services.kb_sync import kb_sync_service

router = APIRouter(prefix="/api/v1/webhooks/knowledge-base", tags=["webhooks"])

@router.post("/confluence", status_code=202)
async def handle_confluence_webhook(
    request: Request,
    x_webhook_secret: str = Header(None, alias="X-Webhook-Secret")
):
    if x_webhook_secret != settings.kb_webhook_secret:
        raise HTTPException(status_code=401, detail="Invalid webhook secret")

    payload = await request.json()

    event_type = payload.get("event", {}).get("type")
    page_id = payload.get("data", {}).get("page", {}).get("id")
    space_key = payload.get("data", {}).get("page", {}).get("space", {}).get("key")

    if not event_type or not page_id:
        logger.warning("invalid_kb_webhook_payload", payload=payload)
        raise HTTPException(status_code=400, detail="Invalid payload")

    document_id = f"{space_key}-{page_id}"

    logger.info("kb_webhook_received", event=event_type, document_id=document_id)

    import asyncio
    asyncio.create_task(kb_sync_service.sync_document(document_id, event_type))  # noqa: RUF006

    return {"status": "accepted", "document_id": document_id}
