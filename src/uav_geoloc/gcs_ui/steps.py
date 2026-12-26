"""Report what a background job is doing, without passing a callback through every layer."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_LISTENER: ContextVar[Callable[[str], None] | None] = ContextVar("step_listener", default=None)


def report_step(step: str) -> None:
    """Tell the running job what happens now. Does nothing outside of a job."""
    listener = _LISTENER.get()
    if listener is not None:
        listener(step)


@contextmanager
def listen_to_steps(listener: Callable[[str], None]) -> Iterator[None]:
    """Send the steps reported by this thread to ``listener``."""
    token = _LISTENER.set(listener)
    try:
        yield
    finally:
        _LISTENER.reset(token)
