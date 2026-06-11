from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware

from app.api.feedback import router as feedback_router
from app.api.pbx_webhooks import router as pbx_router
from app.api.webhooks_kb import router as webhooks_kb_router
from app.api.websocket import router as ws_router
from app.core.config import settings
from app.core.logger import logger, setup_logger
from app.core.metrics import registry
from app.core.telemetry import setup_telemetry
from app.db.database import engine
from app.db.models import Base
from app.services.audio_buffer import audio_buffer_registry


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    setup_logger()
    logger.info("application_starting", host=settings.app_host, port=settings.app_port)

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        logger.info("database_tables_created")

    await audio_buffer_registry.start_background_cleanup()

    yield

    logger.info("application_shutting_down")
    await audio_buffer_registry.stop_background_cleanup()
    await engine.dispose()

def create_app() -> FastAPI:
    app = FastAPI(
        title="AI Copilot WebSocket Server",
        version="0.1.0",
        lifespan=lifespan,
        docs_url="/docs" if settings.app_env != "production" else None,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if settings.app_env == "development" else [],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(pbx_router)
    app.include_router(ws_router)
    app.include_router(feedback_router)
    app.include_router(webhooks_kb_router)

    setup_telemetry(app)

    @app.get("/metrics")
    async def metrics_endpoint():
        from prometheus_client import generate_latest
        return Response(
            content=generate_latest(registry),
            media_type="text/plain; version=0.0.4; charset=utf-8"
        )

    return app

app = create_app()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=settings.app_env == "development",
        log_level=settings.log_level.lower(),
    )
