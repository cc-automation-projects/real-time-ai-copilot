import logging
import sys
from typing import Any

import structlog

from app.core.config import settings
from app.core.context import call_id_var, operator_id_var, session_id_var


def add_context_vars(
    logger: logging.Logger, method_name: str, event_dict: dict[str, Any]
) -> dict[str, Any]:
    event_dict["session_id"] = session_id_var.get()
    event_dict["operator_id"] = operator_id_var.get()
    event_dict["call_id"] = call_id_var.get()
    event_dict["app"] = "ai_copilot"
    return event_dict

def setup_logger() -> None:
    log_level = getattr(logging, settings.log_level.upper(), logging.INFO)

    logging.basicConfig(
        format="%(message)s", stream=sys.stdout, level=log_level
    )

    shared_processors = [
        structlog.contextvars.merge_contextvars,
        add_context_vars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.UnicodeDecoder(),
    ]

    if settings.app_env == "development":
        processors = [*shared_processors, structlog.dev.ConsoleRenderer(colors=True)]
    else:
        processors = [*shared_processors, structlog.processors.JSONRenderer()]

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )

logger = structlog.get_logger("copilot")
