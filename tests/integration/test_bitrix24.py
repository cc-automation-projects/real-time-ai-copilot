import pytest
from unittest.mock import AsyncMock, patch
from app.integrations.crm.bitrix24 import bitrix_client
from app.core.exceptions import BitrixError

@pytest.mark.asyncio
async def test_bitrix_context_fetch_success():
    mock_response_contact = {"result": [{"ID": "100", "NAME": "Иван", "LAST_NAME": "Иванов", "TAGS": "vip,moscow"}]}
    mock_response_deal = {"result": [{"ID": "500", "TITLE": "Продажа тарифа", "STAGE_ID": "PREPARATION"}]}

    with patch.object(bitrix_client.client, 'post', new_callable=AsyncMock) as mock_post:
        mock_post.side_effect = [
            AsyncMock(json=AsyncMock(return_value=mock_response_contact), raise_for_status=AsyncMock()),
            AsyncMock(json=AsyncMock(return_value=mock_response_deal), raise_for_status=AsyncMock())
        ]

        context = await bitrix_client.get_context_by_phone("89001234567")

        assert context is not None
        assert context.contact_id == "100"
        assert context.contact_name == "Иван Иванов"
        assert context.is_vip is True
        assert context.deal_id == "500"
        assert mock_post.call_count == 2

@pytest.mark.asyncio
async def test_bitrix_circuit_breaker_trips():
    with patch.object(bitrix_client.client, 'post', new_callable=AsyncMock) as mock_post:
        mock_response = AsyncMock()
        mock_response.raise_for_status.side_effect = Exception("Internal Server Error")
        mock_post.return_value = mock_response

        for _ in range(4):
            try:
                await bitrix_client.get_context_by_phone("89001234567")
            except Exception:
                pass

        assert mock_post.call_count <= 3
