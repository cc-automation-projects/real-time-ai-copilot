import functools
import time
from collections.abc import Callable
from typing import Any, TypeVar

from app.core.context import session_id_var
from app.core.logger import logger
from app.core.metrics import PIPELINE_STAGE_DURATION, REDIS_OPERATION_DURATION

F = TypeVar('F', bound=Callable[..., Any])

def measure_latency(stage_name: str, metric_type: str = "pipeline") -> Callable[[F], F]:
    def decorator(func: F) -> F:
        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            start_time = time.perf_counter()
            session_id = session_id_var.get() or "unknown"

            try:
                result = await func(*args, **kwargs)
                return result
            finally:
                duration = time.perf_counter() - start_time

                if metric_type == "redis":
                    REDIS_OPERATION_DURATION.labels(operation=stage_name).observe(duration)
                else:
                    PIPELINE_STAGE_DURATION.labels(stage=stage_name, session_id=session_id).observe(duration)

                if duration > 0.1:
                    logger.warning(
                        "slow_operation_detected",
                        stage=stage_name,
                        duration_sec=round(duration, 4),
                        session_id=session_id
                    )

        return wrapper
    return decorator
