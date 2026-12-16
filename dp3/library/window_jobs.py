"""Coordinate resumable window indexing outside the Streamlit render thread."""

from threading import Lock, Thread

from dp3.query.search import SimilarityIndex
from .window_index import build_window_index


class WindowBuild:
    def __init__(self, seconds: int, builder=None):
        self._builder = builder or build_window_index
        self._seconds = seconds
        self._lock = Lock()
        self._latest: SimilarityIndex | None = None
        self._pending: SimilarityIndex | None = None
        self._running = False
        self._error: str | None = None

    def status(self) -> tuple[bool, str | None]:
        with self._lock:
            return self._running, self._error

    def request(self, index: SimilarityIndex, *, retry: bool = False) -> None:
        with self._lock:
            if index is self._latest and (not retry or self._running):
                return
            self._latest = index
            self._pending = index
            if not self._running:
                self._running = True
                self._error = None
                Thread(target=self._run, daemon=True, name=f"window-index-{self._seconds}s").start()

    def _run(self) -> None:
        while True:
            with self._lock:
                index = self._pending
                self._pending = None
            assert index is not None
            error = None
            try:
                self._builder(index, seconds=self._seconds)
            except Exception as exc:
                error = str(exc)
            with self._lock:
                if self._pending is None:
                    self._error = error
                    self._running = False
                    return
