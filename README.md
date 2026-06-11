# 🎙️ Real-time AI Copilot для Контакт-Центра

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-green.svg)](https://fastapi.tiangolo.com/)
[![Redis](https://img.shields.io/badge/Redis-DC382D?logo=redis&logoColor=white)](https://redis.io/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-4169E1?logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![Qdrant](https://img.shields.io/badge/Qdrant-5C3FF3?logo=qdrant&logoColor=white)](https://qdrant.tech/)
[![React](https://img.shields.io/badge/React-20232A?logo=react&logoColor=61DAFB)](https://reactjs.org/)
[![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)](https://docker.com/)
[![WebSocket](https://img.shields.io/badge/WebSocket-010101?logo=socket.io&logoColor=white)]()

**Enterprise-система интеллектуальной поддержки операторов в реальном времени.** 
Превращает пассивные звонки в управляемые диалоги, предоставляя оператору контекстно-зависимые подсказки, скрипты и регламенты с задержкой < 1 секунды, без сохранения аудио на диск.

---

## 📖 О проекте

**AI-Copilot** — это неблокирующий интеллектуальный ассистент, работающий **параллельно** с живым разговором оператора и клиента. Система в реальном времени слушает аудиопоток звонка, транскрибирует его с разделением на роли (оператор/клиент), анализирует контекст последних реплик и мгновенно выводит на экран оператора релевантные подсказки: готовые ответы, ссылки на регламенты, карточки товаров, скрипты отработки возражений.

Система решает ключевую проблему контакт-центров: когнитивную перегрузку оператора и долгое время поиска информации (AHT). В отличие от классических пост-звоночных аналитических систем, этот Copilot работает **стримингово**:
1. Слушает диалог в реальном времени.
2. Мгновенно транскрибирует речь и определяет, кто говорит (диаризация).
3. Извлекает сущности (NER) и намерения (Intent).
4. Выполняет гибридный поиск (Dense + Sparse) в векторной базе знаний с учетом контекста из CRM (Битрикс24).
5. Переранжирует результаты (Cross-Encoder) и суммаризирует их через LLM.
6. Мгновенно доставляет структурированную подсказку в UI-виджет оператора.

**Ключевые особенности архитектуры:**
- **In-memory processing** — аудиопоток никогда не сохраняется на диск, обрабатывается только в RAM для соблюдения 152-ФЗ.
- **Streaming pipeline** — все этапы (ASR → диаризация → NLU → RAG → UI) работают потоково, без ожидания окончания всего звонка.
- **Non-intrusive UI** — подсказки появляются в виде плавающего виджета, не блокируя работу оператора в CRM.
- **Feedback loop** — оператор оценивает каждую подсказку (👍/👎/✏️), данные используются для дообучения и улучшения релевантности.
- **Context-aware** — система учитывает не только последнюю фразу, но и историю диалога, данные сделки из Битрикс24 и профиль клиента.

**Пример сценария:**  
*Клиент:* «У меня не работает оплата через СБП, приложение выдаёт ошибку 503».  
*Система (за 0.8 сек):* 
1. Транскрибирует фразу, определяет роль (клиент).
2. Извлекает сущности: `проблема=оплата`, `канал=СБП`, `ошибка=503`.
3. Ищет в Qdrant: находит регламент "Решение ошибок СБП" + карточку "Статус сервиса платежей".
4. Показывает оператору: *"Клиент сообщает об ошибке 503 при оплате через СБП. Предложите альтернативу: оплата картой через веб-кабинет или перевод по реквизитам. [Ссылка на регламент]"*.

**Бизнес-задача:**
1. **Снижение когнитивной нагрузки оператора:** Оператор не должен помнить тысячи регламентов, продуктовых условий и скриптов. Copilot подставляет нужную информацию в нужный момент.
2. **Сокращение среднего времени обработки звонка (AHT):** Оператор тратит 30-60 секунд на поиск информации в базе знаний. Copilot сокращает это до 2-3 секунд.
3. **Повышение качества консультаций (FCR — First Contact Resolution):** Мгновенный доступ к актуальным регламентам снижает количество ошибок и повторных обращений.
4. **Ускорение онбординга новичков:** Новый оператор с Copilot выходит на уровень опытного за 2 недели вместо 2 месяцев.
5. **Снижение нагрузки на супервайзеров:** Операторы реже отвлекают руководителей вопросами "а как тут?".
6. **Стандартизация качества:** Все операторы получают одинаково качественные подсказки, основанные на актуальной базе знаний.

---

## 🏗️ Архитектура системы

### 1. Высокоуровневая архитектура компонентов
Система построена по принципам микросервисной архитектуры с четким разделением ответственности и гарантией обработки данных в оперативной памяти (In-Memory).

```mermaid
graph TD
    subgraph ClientLayer [Клиентский уровень]
        Operator[👨‍💻 Оператор КЦ]
        Widget[🖥️ React Web Component]
    end

    subgraph Telephony [Телефония и Вход]
        ATS[📞 АТС / Softphone]
        WS[⚡ FastAPI WebSocket Gateway]
    end

    subgraph AICore [Ядро ИИ-обработки Real-time]
        VAD[🎙️ Silero VAD]
        ASR[🗣️ Yandex SpeechKit Streaming]
        NLU[🧠 NLU: NER + Intent]
        RAG[🔍 Hybrid RAG Pipeline]
        LLM[🤖 YandexGPT Summarizer]
    end

    subgraph DataLayer [Данные и Интеграции]
        Redis[(🗄️ Redis: Sessions & Cache)]
        Qdrant[(🌌 Qdrant: Vector DB)]
        PG[(🗃️ PostgreSQL: Audit & Feedback)]
        CRM[🏢 Bitrix24 API]
        KB[📚 Confluence/Notion KB]
    end

    ATS -->|Audio Stream PCM 16kHz| WS
    WS -->|Binary Chunks| VAD
    VAD -->|Speech Segments| ASR
    ASR -->|Final Transcript| NLU
    NLU -->|Query + Entities| RAG
    CRM -.->|Context Filter| RAG
    RAG -->|Top-K Chunks| LLM
    LLM -->|Summary| WS
    WS -->|JSON Suggestion| Widget
    Widget -->|Feedback| WS
    WS -->|Async Save| PG
    KB -.->|Webhook Sync| Qdrant
```

### 2. Поток данных в реальном времени (Real-time Data Flow)
Детализация пайплайна обработки одной реплики клиента. Все этапы оптимизированы для достижения P95 latency < 1000 мс.

```mermaid
graph LR
    A[🎤 Аудио-чанк 20мс] --> B{Silero VAD}
    B -->|Тишина| C[Игнорировать / Дроп]
    B -->|Речь| D[Yandex ASR Streaming]
    D -->|Final Transcript| E[NLU: NER + Intent]
    E --> F{Semantic Cache?}
    F -->|Hit| G[Возврат кэшированного ответа ~5мс]
    F -->|Miss| H[Hybrid Search: Dense + Sparse]
    H --> I[Cross-Encoder Reranker]
    I --> J[LLM Summarization + CRM Context]
    J --> K[📤 Отправка в UI Оператора]
    
    style G fill:#d4edda,stroke:#28a745,stroke-width:2px
    style K fill:#cce5ff,stroke:#007bff,stroke-width:2px
```

### 3. Sequence Diagram: Жизненный цикл подсказки
Как система реагирует на фразу клиента от момента звука до появления текста на экране.

```mermaid
sequenceDiagram
    autonumber
    actor Client as Клиент
    participant WS as WebSocket Gateway
    participant VAD as Silero VAD
    participant ASR as Yandex SpeechKit
    participant NLU as NLU Service
    participant RAG as Hybrid RAG + Rerank
    participant LLM as YandexGPT
    participant UI as React Widget

    Client->>WS: 🎙️ "У меня ошибка 503 при оплате"
    WS->>VAD: Stream audio chunks (16kHz PCM)
    VAD-->>WS: Event: Speech Ended (300ms silence)
    WS->>ASR: Send accumulated buffer
    ASR-->>WS: Final Transcript: "ошибка 503 при оплате"
    WS->>NLU: Extract entities & intent
    NLU-->>WS: Intent: TECH_ISSUE, Entity: ERROR_503
    WS->>RAG: Query: "ошибка 503 при оплате TECH_ISSUE"
    RAG->>RAG: 1. Fetch Top-15 (Dense + Sparse)
    RAG->>RAG: 2. Cross-Encoder Rerank to Top-3
    RAG-->>WS: Top-3 relevant chunks
    WS->>LLM: Summarize chunks + Bitrix Context (VIP)
    LLM-->>WS: "Клиент VIP. Ошибка 503: возврат авто за 3 дня."
    WS->>UI: 📤 Push Suggestion (Confidence: 92%)
    UI-->>Client: 👁️ Оператор читает и озвучивает
    UI-->>WS: 👍 Feedback (Action: spoken)
```

---

## 📚 Карта документации

Проект обладает исчерпывающей, поэтапной документацией. Используйте ссылки ниже для перехода к нужному уровню детализации.

### 📋 Общее описание и стратегия
| Документ | Описание |
| :--- | :--- |
| 📄 **[specification.md](docs/specification.md)** | Полное Техническое Задание: бизнес-цели, KPI, функциональные/нефункциональные требования, стек. |
| 🗺️ **[phases.md](docs/phases.md)** | Высокоуровневая дорожная карта (Roadmap) реализации проекта из 6 этапов. |
| 🔍 **[review.md](docs/review.md)** | **Architecture Review:** Аудит кода, список улучшений для Enterprise-уровня (DI, ONNX, Партиционирование БД, Event-Driven). |

### 🏗️ Этап 1: Фундамент и Инфраструктура
| Документ | Описание |
| :--- | :--- |
| 📦 **[phase_1/step_1.md](docs/phase_1/phase_1_step_1.md)** | Инициализация, Clean Architecture, конфигурация (Pydantic), контекстное логирование. |
| 💾 **[phase_1/step_2.md](docs/phase_1/phase_1_step_2.md)** | **In-Memory Audio Pipeline:** Ring Buffer, защита от OOM, строгое соблюдение 152-ФЗ. |
| 🔄 **[phase_1/step_3.md](docs/phase_1/phase_1_step_3.md)** | Session State Management: асинхронное управление состоянием в Redis со sliding window. |
| 📞 **[phase_1/step_4.md](docs/phase_1/phase_1_step_4.md)** | Интеграция с АТС: Webhook-адаптер, маппинг `call_id`, нормализация данных. |
| 📊 **[phase_1/step_5.md](docs/phase_1/phase_1_step_5.md)** | Observability: Prometheus метрики, декораторы задержек, health checks. |

### 🎙️ Этап 2: Streaming ASR и Диаризация
| Документ | Описание |
| :--- | :--- |
| 🗣️ **[phase_2/step_1.md](docs/phase_2/phase_2_step_1.md)** | Интеграция Yandex SpeechKit Streaming gRPC API, асинхронная оркестрация очередей. |
| 👥 **[phase_2/step_2.md](docs/phase_2/phase_2_step_2.md)** | Гибридная диаризация: Silero VAD + эвристика метаданных + логика смены говорящего (Turn-taking). |

### 🧠 Этап 3: Контекстный анализ и RAG
| Документ | Описание |
| :--- | :--- |
| 🌌 **[phase_3/step_1.md](docs/phase_3/phase_3_step_1.md)** | Развертывание Qdrant, Ingestion Pipeline, lazy-loading эмбеддингов (`multilingual-e5-large`). |
| 🏷️ **[phase_3/step_2.md](docs/phase_3/phase_3_step_2.md)** | Гибридный NER: высокоскоростные Regex + легковесная ML-модель (`asyncio.to_thread`). |
| 🎯 **[phase_3/step_3.md](docs/phase_3/phase_3_step_3.md)** | Intent Classification: Zero-shot классификация (`mDeBERTa-v3`) с эвристическим фолбэком. |
| 🏢 **[phase_3/step_4.md](docs/phase_3/phase_3_step_4.md)** | Интеграция с Битрикс24: асинхронный клиент, Circuit Breaker (`pybreaker`), обогащение контекста. |
| 🔍 **[phase_3/step_5.md](docs/phase_3/phase_3_step_5.md)** | Hybrid Search: реализация Dense + Sparse (BM25) поиска с RRF-слиянием в Qdrant. |
| 📈 **[phase_3/step_6.md](docs/phase_3/phase_3_step_6.md)** | Reranking: внедрение Cross-Encoder (`MiniLM-L12-v2`) для максимальной точности топ-выдачи. |
| 🤖 **[phase_3/step_7.md](docs/phase_3/phase_3_step_7.md)** | LLM Summarization: строгий промптинг YandexGPT, жесткие таймауты и Graceful Degradation. |
| ⚡ **[phase_3/step_8.md](docs/phase_3/phase_3_step_8.md)** | Оптимизация: Гибридное семантическое кэширование (Exact Hash + Cosine Similarity) для снижения задержки до ~5 мс. |

### 🖥️ Этап 4: UI и доставка подсказок
| Документ | Описание |
| :--- | :--- |
| 💻 **[phase_4/steps.md](docs/phase_4/phase_4_steps.md)** | React Web Component (Shadow DOM), устойчивый WebSocket-клиент с Exponential Backoff, цветовая индикация уверенности, Drag-and-Drop, интеграция фидбека. |

### 🔄 Этап 5: Feedback Loop и дообучение
| Документ | Описание |
| :--- | :--- |
| 📝 **[phase_5/steps_1_2_3.md](docs/phase_5/phase_5_steps_1_2_3.md)** | Сбор фидбека (REST API), автоматический Root Cause Analysis через LLM, Webhook-синхронизация базы знаний. |
| 🧬 **[phase_5/steps_4_5.md](docs/phase_5/phase_5_steps_4_5.md)** | Fine-tuning Reranker (скрипты экспорта датасета и обучения), дашборд для методистов (Superset/Grafana). |

### 🚀 Этап 6: Production Hardening и Масштабирование
| Документ | Описание |
| :--- | :--- |
| 🛡️ **[phase_6/steps_1_2_3.md](docs/phase_6/phase_6_steps_1_2_3.md)** | Нагрузочное тестирование (Locust WebSocket), Graceful Degradation (fallbacks), Multi-stage Dockerfile, K8s Deployment с Graceful Shutdown. |
| 📡 **[phase_6/steps_4_5.md](docs/phase_6/phase_6_steps_4_5.md)** | OpenTelemetry Tracing, Prometheus Alerting Rules, стратегия безопасного запуска (Shadow Mode → Canary → Full Rollout) через Feature Flags. |

---

## 🛠️ Технологический стек

*   **Backend & API:** Python 3.12, FastAPI, Uvicorn, Gunicorn, Pydantic V2, `dishka` (DI).
*   **AI & Orchestration:** YandexGPT Pro, LangChain Core, Custom Async Pipelines.
*   **Voice Processing:** Yandex SpeechKit (gRPC Streaming), Silero VAD (ONNX), Pyannote (fallback).
*   **Data & Storage:** Qdrant (Hybrid Vector Search), Redis (Sessions, Semantic Cache, Pub/Sub), PostgreSQL (Partitioned Audit Logs), PgBouncer.
*   **ML & NLP:** `sentence-transformers` (E5-Large, MiniLM Reranker), `fastembed` (Sparse/BM25), `DeepPavlov`/`ruBERT` (NER).
*   **Frontend:** React, TypeScript, Vite, Tailwind CSS, Web Components (Shadow DOM).
*   **DevOps & Observability:** Docker, Kubernetes (HPA, Graceful Shutdown), Prometheus, Grafana, OpenTelemetry, Locust, Pre-commit (Ruff, MyPy).

---

## ⚡ Быстрый старт (Local Development)

1. **Клонирование и установка зависимостей:**
   ```bash
   git clone <repository-url>
   cd ai-copilot
   poetry install
   # Предварительная загрузка моделей (опционально, но рекомендуется)
   poetry run python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('intfloat/multilingual-e5-large', device='cpu')"
   ```

2. **Настройка окружения:**
   ```bash
   cp .env.example .env
   # Заполните YANDEX_CLOUD_IAM_TOKEN, YANDEX_CLOUD_FOLDER_ID, BITRIX24_WEBHOOK_URL
   ```

3. **Запуск инфраструктуры (Docker Compose):**
   ```bash
   docker compose up -d redis postgres qdrant
   # Инициализация БД и загрузка тестовых знаний
   poetry run python scripts/ingest_kb.py
   ```

4. **Запуск приложения:**
   ```bash
   poetry run uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
   ```
   *API документация: `http://localhost:8000/docs`*
   *Метрики Prometheus: `http://localhost:8000/metrics`*

---

## 🔒 Безопасность и Комплаенс (152-ФЗ)

Проект спроектирован с учетом строгих требований к обработке персональных данных в РФ:
1. **In-Memory Processing:** Аудиопоток обрабатывается исключительно в `AudioRingBuffer` (RAM). Запись на диск (`tempfile`, `wav`) архитектурно запрещена.
2. **PII Masking:** Перед отправкой любого текста в LLM (YandexGPT), данные проходят через локальный `presidio-analyzer` для замены телефонов, паспортов и карт на токены.
3. **Data Localization:** Все компоненты (БД, векторное хранилище, LLM-провайдер) развернуты в контуре РФ (Yandex Cloud).
4. **Audit Trail:** Каждое действие агента логируется в PostgreSQL с неизменяемыми временными метками и замаскированными payload'ами.

---

## 🚦 Статус проекта и следующие шаги

✅ **Архитектура и дизайн:** Завершены.  
✅ **Детальная спецификация (Этапы 1-6):** Завершены.  
✅ **Кодовая база (Core Pipeline):** Реализована и готова к интеграционному тестированию.  
