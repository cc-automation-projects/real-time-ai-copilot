# 📁 Полная структура проекта Enterprise Real-Time AI Copilot

Ниже представлена исчерпывающая структура проекта **AI-Copilot** (Enterprise-система интеллектуальной поддержки операторов в реальном времени). Архитектура разделена на бэкенд (FastAPI Streaming Pipeline), фронтенд (React Web Component) и инфраструктуру, строго соответствуя описанным 6 этапам реализации.

---

## 🌳 Дерево проекта

```text
ai_copilot/
│
├── 📄 README.md                          # Главная документация, архитектура, Mermaid-диаграммы
├── 📄 specification.md                   # Техническое задание (ТЗ), бизнес-цели, KPI (AHT, FCR)
├── 📄 phases.md                          # Дорожная карта (Roadmap) реализации (6 этапов)
├── 📄 review.md                          # Architecture Review и улучшения для Enterprise
│
├── 📄 pyproject.toml                     # Зависимости бэкенда (FastAPI, ONNX, Qdrant, pybreaker и др.)
├── 📄 package.json                       # Зависимости фронтенда (React, TypeScript, Vite)
├── 📄 .env.example                       # Шаблон переменных окружения
├── 📄 .env                               # Локальные переменные (в .gitignore)
├── 📄 .gitignore                         # Исключения для Git
├── 📄 docker-compose.yml                 # Локальная инфраструктура (FastAPI, Qdrant, Redis, Postgres)
├── 📄 Dockerfile.backend                 # Multi-stage build для бэкенда (оптимизация под CPU/GPU)
├── 📄 Dockerfile.frontend                # Сборка React Web Component в изолированный JS-бандл
│
├── 📂 app/                               # 🚀 Бэкенд: Streaming Pipeline (FastAPI)
│   ├── __init__.py
│   ├── main.py                           # Точка входа FastAPI, регистрация роутеров и WebSocket
│   │
│   ├── 📂 core/                          # ⚙️ Ядро и конфигурация
│   │   ├── __init__.py
│   │   ├── config.py                     # Pydantic Settings (Yandex keys, Qdrant, Bitrix, Redis)
│   │   ├── logger.py                     # structlog с привязкой к call_id и session_id
│   │   ├── telemetry.py                  # OpenTelemetry Tracing и Prometheus метрики (latency histograms)
│   │   └── feature_flags.py              # Управление Canary Release и Shadow Mode через Redis
│   │
│   ├── 📂 pipeline/                      # 🌊 Управление потоковым аудио и сессиями
│   │   ├── __init__.py
│   │   ├── session_manager.py            # Redis sliding window для управления состоянием звонка
│   │   ├── jitter_buffer.py              # In-Memory Ring Buffer на базе numpy (строго в RAM, 152-ФЗ)
│   │   └── state_machine.py              # Конечный автомат звонка (подключение → речь → анализ → завершение)
│   │
│   ├── 📂 asr/                           # 🎤 Распознавание речи и диаризация
│   │   ├── __init__.py
│   │   ├── vad.py                        # Silero VAD (ONNX Runtime) для отсечения тишины
│   │   ├── yandex_streaming.py           # Асинхронный gRPC-клиент Yandex SpeechKit (partial_results)
│   │   └── diarization.py                # Гибридная диаризация: метаданные АТС + pyannote.audio (fallback)
│   │
│   ├── 📂 nlu/                           # 🧠 Понимание контекста
│   │   ├── __init__.py
│   │   ├── ner.py                        # Гибридный NER: Regex (быстрый) + ruBERT/DeepPavlov (асинхронный поток)
│   │   └── intent.py                     # Zero-shot классификация намерений (mDeBERTa-v3)
│   │
│   ├── 📂 rag/                           # 🔍 Поиск и генерация подсказок
│   │   ├── __init__.py
│   │   ├── qdrant_client.py              # Hybrid Search: Dense (multilingual-e5-large) + Sparse (BM25)
│   │   ├── reranker.py                   # Переранжирование топ-выдачи через Cross-Encoder (MiniLM-L12-v2)
│   │   ├── summarizer.py                 # LLM-суммаризация (YandexGPT) с asyncio.wait_for и Graceful Degradation
│   │   └── semantic_cache.py             # Кэширование в Redis (Exact Hash + Cosine Similarity) для снижения задержки
│   │
│   ├── 📂 integrations/                  # 🔗 Внешние системы
│   │   ├── __init__.py
│   │   ├── bitrix24.py                   # Async REST API клиент с pybreaker (Circuit Breaker)
│   │   └── telephony.py                  # Webhook-обработчики для Mango Office / Asterisk ARI (маппинг call_id)
│   │
│   ├── 📂 api/                           # 🌐 API эндпоинты
│   │   ├── __init__.py
│   │   ├── websocket.py                  # Обработка бинарного PCM-потока (16kHz, 16-bit, mono)
│   │   ├── feedback.py                   # REST API для сохранения оценок операторов (👍/👎/✏️)
│   │   └── health.py                     # Liveness/Readiness пробы для Kubernetes
│   │
│   └── 📂 feedback/                      # 🔄 Обратная связь и аналитика
│       ├── __init__.py
│       ├── db.py                         # Async SQLAlchemy модели (партиционированные таблицы PostgreSQL)
│       └── root_cause_analyzer.py        # Фоновый LLM-анализ причин негативных оценок
│
├── 📂 frontend/                          # 💻 UI-виджет оператора (React)
│   ├── 📂 src/
│   │   ├── main.tsx                      # Точка входа для сборки Web Component
│   │   ├── CopilotWidget.tsx             # Основной компонент (Shadow DOM, drag-and-drop)
│   │   ├── ws-client.ts                  # WebSocket-клиент с Exponential Backoff и автопереподключением
│   │   ├── 📂 components/
│   │   │   ├── SuggestionCard.tsx        # Карточка подсказки с цветовой индикацией уверенности
│   │   │   ├── FeedbackButtons.tsx       # Кнопки 👍/👎/✏️ и поле для исправления текста
│   │   │   └── SourceLink.tsx            # Ссылка на источник (регламент, дата обновления)
│   │   └── 📂 styles/
│   │       └── theme.css                 # Адаптация под темы оформления Битрикс24
│   ├── vite.config.ts                    # Конфигурация сборки в изолированный Web Component
│   └── package.json
│
├── 📂 scripts/                           # 🛠️ Служебные и ML-скрипты
│   ├── ingest_knowledge.py               # Ingestion Pipeline: парсинг Confluence/Notion → эмбеддинги → Qdrant
│   ├── fine_tune_reranker.py             # Офлайн-пайплайн дообучения Cross-Encoder на парах "запрос-релевантный_ответ"
│   └── export_feedback_dataset.py        # Экспорт негативных примеров из PostgreSQL для обучения
│
├── 📂 tests/                             # 🧪 Тестирование (pytest + Playwright)
│   ├── __init__.py
│   ├── test_jitter_buffer.py             # Тесты In-Memory буфера (отсутствие записи на диск, обработка джиттера)
│   ├── test_vad_and_asr.py               # Тесты Silero VAD и моки Yandex Streaming gRPC
│   ├── test_hybrid_search.py             # Тесты Qdrant Dense + Sparse + Reranker
│   ├── test_bitrix_circuit_breaker.py    # Тесты срабатывания pybreaker при сбоях Битрикс24
│   ├── test_graceful_degradation.py      # Тесты фолбэка на сырые чанки при таймауте LLM
│   └── test_frontend_e2e.py              # Playwright тесты: подключение WS, отображение подсказок, отправка фидбека
│
├── 📂 k8s/                               # 🏗️ Kubernetes манифесты
│   ├── deployment.yaml                   # Деплоймент с limits/requests, preStop hook (terminationGracePeriodSeconds: 60)
│   ├── hpa.yaml                          # Horizontal Pod Autoscaler по утилизации CPU и длине очереди ASR
│   └── service.yaml                      # Внутренний и внешний сервисы
│
├── 📂 terraform/                         # Инфраструктура как код
│   ├── main.tf                           # Qdrant Cloud, Managed PostgreSQL, Redis, Kubernetes cluster
│   └── variables.tf
│
├── 📂 monitoring/                        # 📊 Наблюдаемость
│   ├── prometheus-rules.yaml             # Алерты: ASR latency > 300ms, Pipeline latency > 1.5s, Circuit Breaker Open
│   └── grafana-dashboard.json            # Дашборд: SAR (Suggestion Acceptance Rate), WER, активные сессии
│
└── 📂 load_tests/                        # 🏋️ Нагрузочное тестирование
    └── locustfile.py                     # Эмуляция 500 одновременных WebSocket-соединений с потоковой отправкой PCM-аудио
```

---

## 📋 Детальное описание по модулям

### 📂 `app/pipeline/` — Сердце потоковой обработки (Этап 1)
| Файл | Назначение |
|---|---|
| `jitter_buffer.py` | **Критично для 152-ФЗ.** Реализация кольцевого буфера (Ring Buffer) на `numpy`. Аудио обрабатывается исключительно в RAM,_chunks_ передаются в ASR, после чего немедленно очищаются из памяти. Никакой записи на диск. |
| `session_manager.py` | Управление жизненным циклом звонка в Redis. Хранит метаданные (call_id, operator_id, client_id), историю последних 5 реплик и текущий статус. Использует TTL для автоматической очистки. |

### 📂 `app/asr/` — Распознавание и разделение ролей (Этап 2)
| Файл | Назначение |
|---|---|
| `vad.py` | Обертка над **Silero VAD (ONNX)**. Фильтрует тишину и фоновый шум до того, как аудио попадет в платный/тяжелый ASR, экономя ресурсы и снижая WER. |
| `yandex_streaming.py` | Асинхронный gRPC-клиент. Отправляет чанки аудио и слушает поток `partial_results` для мгновенного обновления транскрипции в UI до окончания фразы. |
| `diarization.py` | **Гибридный подход:** Сначала пытается определить роль по метаданным АТС (кто инициировал передачу голоса). Если данные противоречивы (перебивание), запускает легковесный `pyannote.audio` как fallback. |

### 📂 `app/nlu/` — Понимание намерений (Этап 3)
| Файл | Назначение |
|---|---|
| `ner.py` | Двухуровневая система: 1) Мгновенный Regex для сумм, дат, номеров заказов. 2) Асинхронный вызов `ruBERT` в отдельном потоке для сложных сущностей, чтобы не блокировать основной поток. |
| `intent.py` | Zero-shot классификатор (`mDeBERTa-v3`). Определяет, является ли реплика жалобой, вопросом или возражением, чтобы триггерить RAG только при необходимости. |

### 📂 `app/rag/` — Поиск и генерация (Этап 3)
| Файл | Назначение |
|---|---|
| `qdrant_client.py` | Выполняет **Hybrid Search**: объединяет результаты векторного поиска (`multilingual-e5-large`) и лексического (BM25) для максимальной точности. |
| `reranker.py` | Переранжирует топ-5 результатов с помощью **Cross-Encoder** (`MiniLM-L12-v2`), значительно повышая релевантность перед отправкой в LLM. |
| `summarizer.py` | Формирует финальную подсказку через YandexGPT. Использует `asyncio.wait_for` (строгий таймаут 1.0 сек). При таймауте срабатывает **Graceful Degradation**: отдает оператору сырой, но отранжированный чанк из базы знаний. |
| `semantic_cache.py` | Проверяет Redis на наличие похожих запросов (Cosine Similarity > 0.95). Если найдено, возвращает кэшированную подсказку за < 50 мс, минуя весь пайплайн. |

### 📂 `app/integrations/` — Внешние системы (Этап 3 и 4)
| Файл | Назначение |
|---|---|
| `bitrix24.py` | Асинхронный клиент для получения контекста сделки. **Обязательно обернут в `pybreaker`**. Если Битрикс24 не отвечает, пайплайн продолжает работу, используя только локальный контекст звонка, не блокируя оператору эфир. |
| `telephony.py` | Принимает вебхуки от АТС при начале звонка, инициализирует сессию в Redis и маппит внешний `call_id` на внутренний `session_id`. |

### 📂 `frontend/` — UI-виджет (Этап 4)
| Файл | Назначение |
|---|---|
| `CopilotWidget.tsx` | Собирается как **Web Component** с использованием Shadow DOM. Это гарантирует, что стили и JS виджета не конфликтуют с DOM Битрикс24. Поддерживает drag-and-drop. |
| `ws-client.ts` | Устойчивый клиент. При обрыве связи использует **Exponential Backoff** для переподключения, не создавая шторм запросов к серверу. |
| `SuggestionCard.tsx` | Визуализация с цветовой кодировкой: 🟢 (>80% уверенности), 🟡 (60-80%), 🔴 (<60%). Содержит кнопки "Скопировать", "Вставить в чат". |

### 📂 `app/feedback/` — Петля улучшения (Этап 5)
| Файл | Назначение |
|---|---|
| `db.py` | Async SQLAlchemy модели. Таблица `operator_feedback` является **партиционированной** (по месяцам) для обеспечения высокой скорости записи и чтения при больших объемах данных. |
| `root_cause_analyzer.py` | Фоновая задача, которая берет негативные оценки (👎) и прогоняет их через LLM для классификации причины: "устаревший регламент", "галлюцинация", "нерелевантный контекст". |

---

## 🎯 Ключевые архитектурные паттерны в коде

1. **Strict In-Memory Processing (152-ФЗ):** Аудиопоток обрабатывается исключительно через `jitter_buffer.py` (numpy arrays). Отсутствуют любые вызовы `open(..., 'wb')` для аудиофайлов.
2. **Graceful Degradation (Постепенная деградация):** Если любой этап (Qdrant, LLM, Bitrix24) превышает таймаут, система не "виснет" и не рвет WebSocket. Она возвращает лучший доступный результат (например, сырой чанк вместо LLM-саммари) или молча продолжает слушать.
3. **Circuit Breaker для CRM:** Интеграция с Битрикс24 изолирована. При массовых сбоях CRM цепь размыкается, предотвращая накопление зависших задач в Event Loop.
4. **Shadow DOM Isolation:** Фронтенд упакован в Web Component, что делает его "пуленепробиваемым" для встраивания в любую CRM (Битрикс24, amoCRM, самописные системы) без конфликтов CSS/JS.
5. **Feature Flags via Redis:** Позволяет включать Shadow Mode (система работает, но не показывает подсказки, только логирует) или Canary Release (10% операторов) без перезапуска подов.

---

## 📊 Статистика проекта

| Метрика | Значение |
|---|---|
| **Python-файлов исходного кода** | 22 |
| **TypeScript/React файлов** | 8 |
| **ML-моделей (Inference)** | 5 (Silero VAD, Yandex ASR, ruBERT, mDeBERTa, Cross-Encoder) |
| **Векторная база** | Qdrant (Dense + Sparse) |
| **Задержка пайплайна (Target)** | < 1.0 сек (End-to-End от конца фразы до UI) |
| **Нагрузочная емкость** | 500+ одновременных WebSocket-сессий на 1 под (при оптимизации) |

---

## 🚀 Быстрая навигация по коду

**Хотите понять, как работает конкретный сценарий?**

1. **"Как аудио попадает в систему и не сохраняется на диск?"** → `app/api/websocket.py` → `app/pipeline/jitter_buffer.py` → `app/asr/vad.py`.
2. **"Как система понимает, что нужно дать подсказку?"** → `app/asr/yandex_streaming.py` (получил текст) → `app/nlu/intent.py` (триггер) → `app/rag/qdrant_client.py` (поиск).
3. **"Что будет, если Битрикс24 или LLM 'упадут' во время звонка?"** → `app/integrations/bitrix24.py` (Circuit Breaker) → `app/rag/summarizer.py` (Graceful Degradation на сырой чанк).
4. **"Как оператор оценивает подсказку и как это улучшает систему?"** → `frontend/src/components/FeedbackButtons.tsx` → `app/api/feedback.py` → `app/feedback/root_cause_analyzer.py` → `scripts/fine_tune_reranker.py`.
5. **"Как безопасно обновить систему без разрыва 500 звонков?"** → `k8s/deployment.yaml` (`preStop` hook, `terminationGracePeriodSeconds: 60`) + `app/core/feature_flags.py` (Canary rollout).

Эта структура представляет собой готовый к производству (Production-Ready) шаблон Enterprise-уровня, учитывающий все требования к производительности, безопасности (152-ФЗ) и отказоустойчивости.