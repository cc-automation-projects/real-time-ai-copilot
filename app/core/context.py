from contextvars import ContextVar

session_id_var: ContextVar[str | None] = ContextVar("session_id", default=None)
operator_id_var: ContextVar[str | None] = ContextVar("operator_id", default=None)
call_id_var: ContextVar[str | None] = ContextVar("call_id", default=None)

def set_session_context(session_id: str, operator_id: str, call_id: str) -> None:
    session_id_var.set(session_id)
    operator_id_var.set(operator_id)
    call_id_var.set(call_id)

def clear_session_context() -> None:
    session_id_var.set(None)
    operator_id_var.set(None)
    call_id_var.set(None)
