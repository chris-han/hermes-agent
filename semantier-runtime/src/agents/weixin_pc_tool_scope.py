"""In-process binding for tools invoked by a trusted task execution owner."""

from contextlib import contextmanager
from contextvars import ContextVar


_dispatcher = ContextVar("weixin_pc_task_dispatcher", default=None)


@contextmanager
def bind_dispatcher(dispatcher):
    """Bind a dispatcher whose owner revalidates task and effect authority."""
    token = _dispatcher.set(dispatcher)
    try:
        yield
    finally:
        _dispatcher.reset(token)


def dispatch(operation, args):
    dispatcher = _dispatcher.get()
    if dispatcher is None:
        return {"ok": False, "error": "task_scope_required"}
    try:
        return {"ok": True, "result": dispatcher(operation, args)}
    except PermissionError:
        return {"ok": False, "error": "task_scope_denied"}
