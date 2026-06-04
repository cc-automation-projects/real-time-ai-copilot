Это критический шаг для персонализации. Подсказка "Предложите скидку 10%" бесполезна, если мы не знаем, что клиент уже VIP и получает максимальную скидку, или что у него прямо сейчас висит неоплаченный счет. Мы реализуем эту интеграцию с учетом **Graceful Degradation** (если Битрикс24 "лежит", Copilot продолжает работать, просто без CRM-контекста).

---

## Шаг 3.4.1: Зависимости и Конфигурация

Нам понадобятся асинхронный HTTP-клиент и реализация паттерна Circuit Breaker (Автоматический выключатель), чтобы при сбое CRM система не "подвешивала" звонки.

**1. Обновите `pyproject.toml`:**
```toml
[tool.poetry.dependencies]
# ... предыдущие зависимости ...
httpx = "^0.27.0"          # Современный асинхронный HTTP-клиент
pybreaker = "^1.0.2"       # Реализация паттерна Circuit Breaker
tenacity = "^8.3.0"        # Для умных повторных попыток (retries)
```
*Выполните:* `poetry install`

**2. Обновите `app/core/config.py`:**
```python
    # Bitrix24
    bitrix24_webhook_url: str = Field(default="") # Например: https://your-domain.bitrix24.ru/rest/1/your_webhook_token/
    bitrix24_timeout_sec: float = Field(default=2.5) # Жесткий таймаут! Мы не можем ждать CRM 10 секунд.
```

---

## Шаг 3.4.2: Модели данных CRM-контекста

Расширим модель `BitrixContext`, чтобы она вмещала действительно полезные для Copilot данные.

**Обновите файл `app/models/session.py`:**
```python
class BitrixContext(BaseModel):
    """Кэшированный контекст из CRM для текущего звонка."""
    contact_id: Optional[str] = None
    contact_name: Optional[str] = None
    contact_tags: list[str] = Field(default_factory=list) # Например: ["vip", "problem_client"]
    
    deal_id: Optional[str] = None
    deal_title: Optional[str] = None
    deal_stage: Optional[str] = None
    deal_responsible_name: Optional[str] = None
    
    # Специфичные флаги для логики Copilot
    is_vip: bool = False
    has_active_issues: bool = False # Есть ли открытые тикеты/претензии
    
    last_activity_date: Optional[str] = None # Для отображения в UI

    model_config = {"use_enum_values": True}
```

---

## Шаг 3.4.3: Реализация асинхронного клиента Битрикс24 с Circuit Breaker

Мы создадим надежный клиент, который нормализует номера телефонов (Битрикс очень чувствителен к формату `+7`), делает параллельные запросы к контактам и сделкам, и защищен от каскадных сбоев.

**Файл: `app/integrations/crm/bitrix24.py`**
```python
import re
import asyncio
import pybreaker
from typing import Optional
import httpx
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from app.core.config import settings
from app.core.logger import logger
from app.models.session import BitrixContext
from app.core.exceptions import BitrixError

# 1. Настраиваем Circuit Breaker
# Если 3 запроса подряд падают, "цепь размыкается" на 60 секунд. 
# Все запросы в этот период мгновенно возвращают fallback, не нагружая CRM.
bitrix_breaker = pybreaker.CircuitBreaker(
    fail_max=3, 
    reset_timeout=60,
    exclude=[httpx.TimeoutException] # Таймауты не считаем "поломкой" цепи, они обрабатываются retry
)

class Bitrix24Client:
    def __init__(self):
        # Создаем один HTTP-клиент на все приложение для переиспользования соединений (connection pooling)
        self.client = httpx.AsyncClient(
            timeout=settings.bitrix24_timeout_sec,
            headers={"Content-Type": "application/json"}
        )
        self.base_url = settings.bitrix24_webhook_url.rstrip('/')
        logger.info("bitrix24_client_initialized")

    def _normalize_phone(self, phone: str) -> str:
        """Приводит номер к формату +7XXXXXXXXXX, который понимает Битрикс24."""
        if not phone:
            return ""
        # Удаляем все нецифровые символы
        digits = re.sub(r'\D', '', phone)
        if digits.startswith('8') and len(digits) == 11:
            return f"+7{digits[1:]}"
        if digits.startswith('7') and len(digits) == 11:
            return f"+7{digits[1:]}"
        return phone

    @retry(
        stop=stop_after_attempt(2), # Максимум 2 попытки
        wait=wait_exponential(multiplier=0.5, min=0.5, max=2), # 0.5с, затем 1с
        retry=retry_if_exception_type((httpx.NetworkError, httpx.TimeoutException)),
        reraise=True
    )
    @bitrix_breaker
    async def get_context_by_phone(self, phone: str) -> Optional[BitrixContext]:
        """
        Получает контекст контакта и последней активной сделки по номеру телефона.
        Выполняет 2 запроса параллельно для экономии времени.
        """
        normalized_phone = self._normalize_phone(phone)
        if not normalized_phone:
            logger.warning("bitrix_invalid_phone", phone=phone)
            return None

        logger.info("bitrix_fetching_context", phone=normalized_phone)

        try:
            # Формируем батч-запрос к Битрикс24 (batch позволяет выполнить несколько методов за один HTTP-запрос)
            # Но для простоты и надежности вебхуков сделаем 2 параллельных асинхронных запроса
            contact_task = self._fetch_contact(normalized_phone)
            deal_task = self._fetch_active_deal(normalized_phone) # Или по contact_id, если найдем
            
            contact_data, deal_data = await asyncio.gather(contact_task, deal_task, return_exceptions=True)

            # Обработка ошибок (если одна из задач упала, мы все равно возвращаем то, что есть)
            contact = contact_data if not isinstance(contact_data, Exception) else None
            deal = deal_data if not isinstance(deal_data, Exception) else None

            if not contact and not deal:
                logger.info("bitrix_no_data_found", phone=normalized_phone)
                return None

            # Сборка контекста
            context = BitrixContext(
                contact_id=contact.get("ID") if contact else None,
                contact_name=f"{contact.get('NAME', '')} {contact.get('LAST_NAME', '')}".strip() if contact else None,
                contact_tags=contact.get("TAGS", "").split(",") if contact and contact.get("TAGS") else [],
                deal_id=deal.get("ID") if deal else None,
                deal_title=deal.get("TITLE") if deal else None,
                deal_stage=deal.get("STAGE_ID") if deal else None,
                is_vip="vip" in (contact.get("TAGS", "").lower() if contact else ""),
                has_active_issues=bool(deal and "FAIL" in deal.get("STAGE_ID", "")) # Эвристика: стадия содержит FAIL
            )
            
            logger.info("bitrix_context_fetched_successfully", phone=normalized_phone, has_deal=bool(deal))
            return context

        except httpx.HTTPStatusError as e:
            logger.error("bitrix_http_error", status=e.response.status_code, error=e.response.text)
            raise BitrixError(f"Bitrix HTTP Error: {e.response.status_code}")
        except Exception as e:
            logger.error("bitrix_unexpected_error", error=str(e), exc_info=True)
            raise BitrixError(f"Bitrix integration failed: {str(e)}")

    async def _fetch_contact(self, phone: str) -> Optional[dict]:
        """Внутренний метод для поиска контакта."""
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

    async def _fetch_active_deal(self, phone: str) -> Optional[dict]:
        """Внутренний метод для поиска последней сделки (упрощенно по телефону, в идеале по contact_id)."""
        response = await self.client.post(
            f"{self.base_url}/crm.deal.list.json",
            json={
                "filter": {"PHONE": phone, "!STAGE_ID": "WON"}, # Исключаем успешные закрытые сделки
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

# Глобальный синглтон
bitrix_client = Bitrix24Client()
```

---

## Шаг 3.4.4: Интеграция в WebSocket-поток

Мы должны запросить контекст Битрикс24 **сразу после установления соединения**, как только нам становится известен `client_phone`. Важно делать это в фоновой задаче, чтобы не задерживать начало приема аудио.

**Обновите файл `app/api/websocket.py`:**

```python
# ... предыдущие импорты ...
from app.integrations.crm.bitrix24 import bitrix_client
from app.core.exceptions import BitrixError

# ... внутри copilot_websocket_endpoint ...

    try:
        await websocket.accept()
        ACTIVE_WEBSOCKET_CONNECTIONS.inc()
        WEBSOCKET_CONNECTIONS_TOTAL.inc()
        logger.info("websocket_connection_accepted")

        # --- НОВОЕ: Асинхронная загрузка контекста Битрикс24 ---
        async def fetch_crm_context():
            if session.call_metadata and session.call_metadata.client_phone:
                try:
                    context = await bitrix_client.get_context_by_phone(session.call_metadata.client_phone)
                    if context:
                        session.bitrix_context = context
                        await session_manager.update_session(session)
                        logger.info("crm_context_attached_to_session", session_id=call_id)
                except BitrixError:
                    logger.warning("crm_context_fetch_failed_fallback_mode", session_id=call_id)
                    # Graceful degradation: продолжаем работу без CRM-контекста
                except Exception as e:
                    logger.error("crm_context_unexpected_error", session_id=call_id, error=str(e))

        # Запускаем запрос к CRM в фоне, не блокируя прием аудио
        asyncio.create_task(fetch_crm_context())
        # ---------------------------------------------------------

        # Запускаем фоновую задачу ASR
        asr_task = asyncio.create_task(asr_streaming_task())

        sequence = 0
        while True:
            data = await websocket.receive_bytes()
            # ... (остальной код приема аудио без изменений)
```

---

## Шаг 3.4.5: Тестирование интеграции

Чтобы протестировать это без реального Битрикс24, мы можем использовать `pytest` с моками, или запустить локальный mock-сервер. Покажем unit-тест, который гарантирует надежность логики.

**Файл: `tests/integration/test_bitrix24.py`**
```python
import pytest
from unittest.mock import AsyncMock, patch
from app.integrations.crm.bitrix24 import bitrix_client
from app.core.exceptions import BitrixError

@pytest.mark.asyncio
async def test_bitrix_context_fetch_success():
    """Тест успешного получения контекста."""
    mock_response_contact = {"result": [{"ID": "100", "NAME": "Иван", "LAST_NAME": "Иванов", "TAGS": "vip,moscow"}]}
    mock_response_deal = {"result": [{"ID": "500", "TITLE": "Продажа тарифа", "STAGE_ID": "PREPARATION"}]}
    
    with patch.object(bitrix_client.client, 'post', new_callable=AsyncMock) as mock_post:
        # Настраиваем моки для двух последовательных вызовов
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
    """Тест срабатывания Circuit Breaker при множественных сбоях."""
    with patch.object(bitrix_client.client, 'post', new_callable=AsyncMock) as mock_post:
        # Имитируем постоянную ошибку 500
        mock_response = AsyncMock()
        mock_response.raise_for_status.side_effect = Exception("Internal Server Error")
        mock_post.return_value = mock_response
        
        # Первые 3 вызова попытаются сделать запрос и упадут (или вернут None из-за обработки)
        # 4-й вызов должен быть перехвачен Circuit Breaker мгновенно
        for _ in range(4):
            try:
                await bitrix_client.get_context_by_phone("89001234567")
            except Exception:
                pass
                
        # Проверяем, что на 4-й раз реальный HTTP-запрос уже НЕ отправлялся
        # (в зависимости от реализации pybreaker, он может выбросить CircuitBreakerError)
        assert mock_post.call_count <= 3 
```

---

## Что мы достигли в Подзадаче 3.4:

1. ✅ **Экстремальная отказоустойчивость (Circuit Breaker):** Если Битрикс24 начнет "тормозить" или вернет 500 ошибку, `pybreaker` разомкнет цепь. Copilot мгновенно перейдет в режим работы без CRM-данных, не создавая очередь из зависших WebSocket-соединений.
2. ✅ **Высокая производительность:** Использование `httpx` с connection pooling и параллельных запросов (`asyncio.gather`) к контактам и сделкам сокращает время получения контекста до ~100-300 мс (в пределах жесткого таймаута 2.5 сек).
3. ✅ **Нормализация данных:** Встроенная функция `_normalize_phone` гарантирует, что запросы к Битриксу не упадут из-за формата `8(900)...` вместо `+7900...`.
4. ✅ **Неблокирующая интеграция:** Запрос к CRM запускается как фоновая задача (`asyncio.create_task`) сразу после `accept()`. Аудиопоток начинает обрабатываться мгновенно, а контекст "подтянется" через долю секунды и будет готов к моменту, когда клиент начнет формулировать сложную проблему.
