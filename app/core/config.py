
from pydantic import Field, RedisDsn
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    app_env: str = Field(default="development")
    app_host: str = Field(default="0.0.0.0")
    app_port: int = Field(default=8000)
    log_level: str = Field(default="INFO")

    redis_url: RedisDsn = Field(default="redis://localhost:6379/0")

    audio_sample_rate: int = Field(default=16000)
    max_audio_buffer_seconds: float = Field(default=60.0)

    yandex_cloud_folder_id: str = Field(default="")
    yandex_cloud_iam_token: str = Field(default="")
    yandex_speechkit_sample_rate: int = Field(default=16000)

    vad_threshold: float = Field(default=0.5)
    vad_min_silence_duration_ms: int = Field(default=300)
    vad_speech_pad_ms: int = Field(default=100)

    qdrant_url: str = Field(default="http://localhost:6333")
    qdrant_api_key: str | None = Field(default=None)
    qdrant_collection_name: str = Field(default="copilot_knowledge_base")

    embedding_model_name: str = Field(default="intfloat/multilingual-e5-large")
    chunk_size_tokens: int = Field(default=512)
    chunk_overlap_tokens: int = Field(default=50)

    bitrix24_webhook_url: str = Field(default="")
    bitrix24_timeout_sec: float = Field(default=2.5)

    reranker_model_name: str = Field(default="cross-encoder/multilingual-MiniLM-L12-v2")
    top_k_candidates: int = Field(default=15)
    top_k_returned: int = Field(default=3)
    reranker_confidence_threshold: float = Field(default=0.0)

    llm_provider: str = Field(default="yandexgpt")
    yandex_gpt_model_uri: str = Field(default="yandexgpt/latest")
    llm_timeout_sec: float = Field(default=1.5)
    llm_temperature: float = Field(default=0.1)

    enable_rag_cache: bool = Field(default=True)
    cache_ttl_seconds: int = Field(default=3600)
    semantic_cache_threshold: float = Field(default=0.95)
    max_cached_queries_per_session: int = Field(default=100)

    database_url: str = Field(default="sqlite+aiosqlite:///./copilot.db")

    kb_webhook_secret: str = Field(default="your_secure_secret_token")

settings = Settings()
