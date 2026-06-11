import asyncio
import re

import httpx
import pybreaker
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.core.config import settings
from app.core.exceptions import BitrixError
from app.core.logger import logger
from app.models.session import BitrixContext

bitrix_breaker = pybreaker.CircuitBreaker(
    fail_max=3,
    reset_timeout=60,
    exclude=[httpx.TimeoutException]
)

class Bitrix24Client:
    def __init__(self):
        self.client = httpx.AsyncClient(
            timeout=settings.bitrix24_timeout_sec,
            headers={"Content-Type": "application/json"}
        )
        self.base_url = settings.bitrix24_webhook_url.rstrip('/')
        logger.info("bitrix24_client_initialized")

    def _normalize_phone(self, phone: str) -> str:
        if not phone:
            return ""
        digits = re.sub(r'\D', '', phone)
        if digits.startswith('8') and len(digits) == 11:
            return f"+7{digits[1:]}"
        if digits.startswith('7') and len(digits) == 11:
            return f"+7{digits[1:]}"
        return phone

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=0.5, min=0.5, max=2),
        retry=retry_if_exception_type((httpx.NetworkError, httpx.TimeoutException)),
        reraise=True
    )
    @bitrix_breaker
    async def get_context_by_phone(self, phone: str) -> BitrixContext | None:
        normalized_phone = self._normalize_phone(phone)
        if not normalized_phone:
            logger.warning("bitrix_invalid_phone", phone=phone)
            return None

        logger.info("bitrix_fetching_context", phone=normalized_phone)

        try:
            contact_task = self._fetch_contact(normalized_phone)
            deal_task = self._fetch_active_deal(normalized_phone)

            contact_data, deal_data = await asyncio.gather(contact_task, deal_task, return_exceptions=True)

            contact = contact_data if not isinstance(contact_data, Exception) else None
            deal = deal_data if not isinstance(deal_data, Exception) else None

            if not contact and not deal:
                logger.info("bitrix_no_data_found", phone=normalized_phone)
                return None

            context = BitrixContext(
                contact_id=contact.get("ID") if contact else None,
                contact_name=f"{contact.get('NAME', '')} {contact.get('LAST_NAME', '')}".strip() if contact else None,
                contact_tags=contact.get("TAGS", "").split(",") if contact and contact.get("TAGS") else [],
                deal_id=deal.get("ID") if deal else None,
                deal_title=deal.get("TITLE") if deal else None,
                deal_stage=deal.get("STAGE_ID") if deal else None,
                is_vip="vip" in (contact.get("TAGS", "").lower() if contact else ""),
                has_active_issues=bool(deal and "FAIL" in deal.get("STAGE_ID", ""))
            )

            logger.info("bitrix_context_fetched_successfully", phone=normalized_phone, has_deal=bool(deal))
            return context

        except httpx.HTTPStatusError as e:
            logger.error("bitrix_http_error", status=e.response.status_code, error=e.response.text)
            raise BitrixError(f"Bitrix HTTP Error: {e.response.status_code}") from e
        except Exception as e:
            logger.error("bitrix_unexpected_error", error=str(e), exc_info=True)
            raise BitrixError(f"Bitrix integration failed: {e!s}") from e

    async def _fetch_contact(self, phone: str) -> dict | None:
        response = await self.client.post(
            f"{self.base_url}/crm.contact.list.json",
            json={
                "filter": {"PHONE": phone},
                "select": ["ID", "NAME", "LAST_NAME", "TAGS"],
                "order": {"DATE_CREATE": "DESC"},
                "start": 0
            }
        )
        response.raise_for_status()
        data = response.json()
        if data.get("result") and len(data["result"]) > 0:
            return data["result"][0]
        return None

    async def _fetch_active_deal(self, phone: str) -> dict | None:
        response = await self.client.post(
            f"{self.base_url}/crm.deal.list.json",
            json={
                "filter": {"PHONE": phone, "!STAGE_ID": "WON"},
                "select": ["ID", "TITLE", "STAGE_ID", "ASSIGNED_BY_NAME"],
                "order": {"DATE_CREATE": "DESC"},
                "start": 0
            }
        )
        response.raise_for_status()
        data = response.json()
        if data.get("result") and len(data["result"]) > 0:
            return data["result"][0]
        return None

    async def close(self):
        await self.client.aclose()

bitrix_client = Bitrix24Client()
