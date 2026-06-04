Чтобы перевести этот проект из категории "отлично спроектированный прототип" в категорию **"Enterprise-система уровня Яндекс/Сбер/Tinkoff"**, необходимо внести ряд глубоких архитектурных и инженерных улучшений. 

Ниже приведен исчерпывающий список доработок, разделенный по доменам, с конкретными примерами кода и конфигураций, которые устраняют скрытые риски масштабирования.

---

### 1. Архитектура: Отказ от глобальных синглтонов в пользу Dependency Injection (DI)

**Проблема:** В текущем коде используются глобальные синглтоны (`session_manager = SessionManager()`). Это усложняет модульное тестирование, создает скрытые зависимости и делает невозможным использование разных конфигураций (например, мок-объектов в тестах) без грязных хаков.
**Решение:** Внедрение современного DI-контейнера. В Python стандартом де-факто для FastAPI становится библиотека **`dishka`** (или `di`).

**Реализация:**
```python
# app/core/di.py
from dishka import Provider, Scope, provide, make_async_container
from app.services.session import SessionManager
from app.services.embedding import EmbeddingService
from app.integrations.crm.bitrix24 import Bitrix24Client

class AppProvider(Provider):
    scope = Scope.REQUEST # Контекст одного HTTP/WebSocket запроса

    @provide(scope=Scope.APP) # Синглтон на уровне приложения
    def get_bitrix_client(self) -> Bitrix24Client:
        return Bitrix24Client()

    @provide(scope=Scope.REQUEST) # Новый инстанс или переиспользуемый на запрос
    def get_session_manager(self, bitrix_client: Bitrix24Client) -> SessionManager:
        return SessionManager(bitrix_client) # Инъекция зависимости

# Инициализация в main.py
from dishka.integrations.fastapi import setup_dishka

container = make_async_container(AppProvider())
app = create_app()
setup_dishka(container=container, app=app)

# Использование в роутере:
from dishka.integrations.fastapi import FromDishka

@router.websocket("/ws/copilot")
async def copilot_endpoint(
    websocket: WebSocket,
    session_manager: FromDishka[SessionManager], # Автоматическая инъекция!
    # ...
):
    pass
```
*Выгода:* 100% тестируемость, явные зависимости, легкая замена реализаций (например, переключение с YandexGPT на локальную LLM через конфиг).

---

### 2. ML-Инференс: Вынос тяжелых моделей из Web-воркеров

**Проблема:** Загрузка моделей `sentence-transformers` или `CrossEncoder` прямо в процесс FastAPI (особенно при использовании Gunicorn с несколькими воркерами) приводит к:
1. Резкому скачку потребления RAM (каждый воркер копирует модель в свою память).
2. "Cold start" задержкам при первом запросе.
3. Блокировке GIL (Global Interpreter Lock) при инференсе, даже с `asyncio.to_thread`, если воркеров мало.

**Решение:** Разделение ответственности. Web-слой занимается только I/O (WebSocket, HTTP), а ML-инференс выносится в отдельный микросервис или фоновые воркеры.

**Вариант А (Простой, но эффективный):** Использование **ONNX Runtime** вместо Hugging Face `transformers`. ONNX работает на CPU в 3-5 раз быстрее и потребляет меньше памяти.
```python
# app/services/onnx_reranker.py
import onnxruntime as ort
import numpy as np

class ONNXReranker:
    def __init__(self, model_path: str):
        # Оптимизация: ограничиваем количество потоков, чтобы не душить CPU сервера
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2 
        options.inter_op_num_threads = 2
        self.session = ort.InferenceSession(model_path, options, providers=['CPUExecutionProvider'])

    def predict(self, pairs: list[list[str]]) -> list[float]:
        # Токенизация и инференс через ONNX (код опущен для краткости)
        # Работает без GIL-блокировок Python
        pass
```

**Вариант Б (Enterprise):** Развертывание **Triton Inference Server** или **vLLM** в отдельном поде Kubernetes с выделенным GPU/CPU, а FastAPI общается с ним по gRPC.

---

### 3. Работа с данными: Оптимизация PostgreSQL и Redis для High-Load

**Проблема:** При 500+ звонках в минуту таблица `agent_audit_logs` и `suggestion_feedback` вырастет до сотен миллионов записей за полгода, что убьет производительность `SELECT` и `INSERT`.
**Решение:** Партиционирование таблиц и использование пула соединений.

**3.1. Партиционирование PostgreSQL (Monthly Partitioning):**
```sql
-- Создание партиционированной таблицы для логов
CREATE TABLE agent_audit_logs (
    id BIGSERIAL,
    session_id VARCHAR,
    timestamp TIMESTAMP NOT NULL,
    step_name VARCHAR,
    input_payload JSONB,
    output_payload JSONB
) PARTITION BY RANGE (timestamp);

-- Создание индексов и партиций (автоматизируется через pg_partman или миграции Alembic)
CREATE INDEX idx_audit_logs_session ON agent_audit_logs (session_id);
CREATE TABLE agent_audit_logs_y2024m10 PARTITION OF agent_audit_logs
    FOR VALUES FROM ('2024-10-01') TO ('2024-11-01');
```
*Выгода:* Удаление старых данных (TTL) происходит мгновенно через `DROP TABLE partition`, а не через медленный `DELETE`, который фрагментирует индексы.

**3.2. Распределенные блокировки (Distributed Locks) в Redis:**
При обновлении сессии из разных асинхронных задач (например, ASR закончил фразу, а в это же время пришел вебхук от Битрикс24) может возникнуть race condition.
```python
# app/services/session.py
async def update_session_safely(self, session_id: str, update_func):
    # Получаем эксклюзивную блокировку на 2 секунды
    lock = self.redis.lock(f"lock:session:{session_id}", timeout=2, blocking_timeout=1)
    if await lock.acquire():
        try:
            session = await self.get_session(session_id)
            update_func(session)
            await self._save(session)
        finally:
            await lock.release()
    else:
        logger.warning("failed_to_acquire_session_lock", session_id=session_id)
```

**3.3. PgBouncer:** Обязательно использовать PgBouncer в режиме `transaction` перед PostgreSQL, чтобы 100 воркеров FastAPI не открывали 100 тяжелых соединений к БД.

---

### 4. Безопасность и Комплаенс (152-ФЗ): Edge-редокция и Управление секретами

**Проблема 1:** Хранение токенов в `.env` или передача PII (персональных данных) в YandexGPT даже на миллисекунду до маскирования.
**Решение:**

**4.1. Интеграция с Yandex Lockbox (или HashiCorp Vault):**
```python
# app/core/secrets.py
import yandexcloud
from yandex.cloud.lockbox.v1.payload_service_pb2 import GetPayloadRequest
from yandex.cloud.lockbox.v1.payload_service_pb2_grpc import PayloadServiceStub

async def get_secret(secret_id: str) -> str:
    # В продакшене кэшировать в памяти с TTL, чтобы не дергать API на каждый запрос
    sdk = yandexcloud.SDK()
    stub = sdk.client(PayloadServiceStub)
    response = stub.Get(GetPayloadRequest(secret_id=secret_id))
    return response.entries[0].text_value
```

**4.2. Строгий PII-гард на границе системы:**
Маскирование должно происходить **до** того, как текст попадет в `ner_service` или `llm_summarizer`. Лучше всего использовать легковесный локальный `presidio-analyzer` в виде отдельного шага пайплайна, который модифицирует текст "на лету".
```python
# Пример строгого пайплайна обработки текста
raw_text = "Мой паспорт 4515 123456, ошибка 503"
safe_text, entities = pii_masker.mask(raw_text) 
# safe_text = "Мой паспорт [RU_PASSPORT], ошибка 503"
# Теперь safe_text можно безопасно отправлять в YandexGPT
```

---

### 5. Надежность: Событийно-ориентированная архитектура (Event-Driven) для не-критичных путей

**Проблема:** Если мы сохраняем фидбек, логи и обновляем CRM синхронно в рамках обработки WebSocket, мы увеличиваем задержку ответа и создаем точки отказа.
**Решение:** Использование брокера сообщений (Kafka или RabbitMQ) для асинхронной обработки.

**Реализация с Kafka (через `aiokafka`):**
```python
# app/services/event_bus.py
from aiokafka import AIOKafkaProducer

class EventBus:
    def __init__(self):
        self.producer = AIOKafkaProducer(
            bootstrap_servers='kafka:9092',
            value_serializer=lambda v: json.dumps(v).encode('utf-8')
        )

    async def publish_feedback(self, feedback_data: dict):
        await self.producer.send_and_wait("copilot_feedback_topic", feedback_data)

# В обработчике WebSocket мы только публикуем событие и сразу возвращаем управление:
await event_bus.publish_feedback({
    "session_id": session_id,
    "rating": -1,
    "corrected_text": "..."
})
# А отдельный Consumer-сервис читает из Kafka, делает LLM-анализ и пишет в PostgreSQL.
```
*Выгода:* WebSocket-обработчик становится сверхбыстрым и отказоустойчивым. Если PostgreSQL "упал", сообщения копятся в Kafka и будут обработаны позже, без потери данных.

---

### 6. Тестирование: Контрактное тестирование (Contract Testing)

**Проблема:** Битрикс24 или Yandex могут изменить формат API, и вы узнаете об этом только когда система упадет в продакшене.
**Решение:** Использование **Schemathesis** или **Pact** для проверки совместимости с внешними API на уровне CI/CD.

```yaml
# .github/workflows/contract-tests.yml
name: Contract Tests
on: [push]
jobs:
  test-bitrix-api:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - name: Run Schemathesis against Bitrix OpenAPI
        run: |
          st run https://your-bitrix-domain.ru/rest/ \
            --checks all \
            --validate-schema false \
            --header "Authorization: Bearer ${{ secrets.BITRIX_TOKEN }}"
```

---

### 7. Конфигурация Kubernetes: Продвинутые настройки для стабильности

Добавьте эти параметры в ваш `deployment.yaml`, чтобы соответствовать лучшим практикам K8s:

```yaml
spec:
  template:
    spec:
      # Предотвращает размещение подов на одном узле, если он упадет
      topologySpreadConstraints:
        - maxSkew: 1
          topologyKey: kubernetes.io/hostname
          whenUnsatisfiable: ScheduleAnyway
          labelSelector:
            matchLabels:
              app: ai-copilot
      
      containers:
      - name: ai-copilot
        # Запрос на вытеснение пода только в крайнем случае
        priorityClassName: high-priority
        
        # Ограничение скорости перезапусков (защита от CrashLoopBackOff)
        # (настраивается на уровне kubelet, но важно помнить)
        
        securityContext:
          runAsNonRoot: true
          runAsUser: 1000
          readOnlyRootFilesystem: true # Запрет записи на диск (требование безопасности)
          allowPrivilegeEscalation: false
```
*Примечание:* При `readOnlyRootFilesystem: true` убедитесь, что временные файлы (если они вдруг нужны) пишутся в `emptyDir` (например, `/tmp`), а модели загружаются в RAM или в специальный volume.

---

### Резюме: Путь к идеальному Production

Если внедрить эти 7 пунктов, ваш проект трансформируется:
1. **DI (`dishka`)** сделает код чистым и тестируемым.
2. **ONNX / Выделенный ML-сервер** решит проблемы с памятью и GIL.
3. **Партиционирование БД + PgBouncer** обеспечат стабильность при росте данных.
4. **Distributed Locks** предотвратят гонки данных в сессиях.
5. **Yandex Lockbox + Edge PII Masking** гарантируют 100% комплаенс 152-ФЗ.
6. **Kafka Event Bus** разгрузит основной поток и гарантирует доставку событий.
7. **Contract Testing** защитит от поломок при изменениях внешних API.

Эти изменения требуют дополнительных усилий на старте, но именно они отличают системы, которые "просто работают на демо", от систем, которые годами стабильно обслуживают миллионы звонков без вмешательства разработчиков.