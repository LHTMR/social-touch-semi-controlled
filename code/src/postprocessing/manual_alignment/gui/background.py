"""Run a function off the GUI thread and deliver its result back to it (Qt)."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Hashable

from PyQt5.QtCore import QObject, pyqtSignal

logger = logging.getLogger(__name__)


class BackgroundRunner(QObject):
    """``submit(key, fn, *args)`` runs ``fn`` in a worker thread; ``done(key, result, error)`` fires on the GUI thread.

    The signal is emitted from the worker and received by objects living in the
    GUI thread, so Qt queues the call: slots never run in the worker. With
    ``synchronous=True`` the function runs inline (tests, headless use).
    """

    done = pyqtSignal(object, object, object)

    def __init__(self, *, synchronous: bool = False, max_workers: int = 2) -> None:
        super().__init__()
        self._synchronous = synchronous
        self._executor = None if synchronous else ThreadPoolExecutor(max_workers=max_workers,
                                                                     thread_name_prefix="alignment-review")

    def submit(self, key: Hashable, fn: Callable[..., Any], *args: Any) -> None:
        if self._executor is None:
            self._run(key, fn, args)
        else:
            self._executor.submit(self._run, key, fn, args)

    def _run(self, key: Hashable, fn: Callable[..., Any], args: tuple) -> None:
        try:
            result, error = fn(*args), None
        except Exception as exc:  # noqa: BLE001 - delivered to the GUI thread, which reports it
            logger.exception("background task %r failed", key)
            result, error = None, exc
        self.done.emit(key, result, error)

    def shutdown(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
