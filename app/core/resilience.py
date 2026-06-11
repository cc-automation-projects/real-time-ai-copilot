from collections.abc import Callable
from functools import wraps
from typing import Any, TypeVar

from app.core.logger import logger

T = TypeVar('T')

def fallback_on_error(fallback_value: Any, error_msg: str):
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        async def wrapper(*args, **kwargs) -> T:
            try:
                return await func(*args, **kwargs)
            except TimeoutError:
                logger.warning(f"{error_msg} (Timeout)", exc_info=False)
                return fallback_value
            except Exception as e:
                logger.error(f"{error_msg} (Exception: {type(e).__name__})", error=str(e), exc_info=True)
                return fallback_value
        return wrapper
    return decorator
