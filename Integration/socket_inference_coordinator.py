"""Run socket inference outside the real-time audio reception path.

Each ``aiMode=2`` session has an ordered queue.  The producer only copies the
PCM chunk into that queue; the model, disk output and result callback run in a
worker.  Training has its own coordinator and executor, so neither kind of
work shares the socket reception path or the other worker's executor.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import queue
import threading
from typing import Callable

InferenceCallback = Callable[[str, bytes], None]


class InferenceCoordinator:
    """Queue ordered audio chunks and process them in a dedicated worker."""

    def __init__(
            self,
            callback: InferenceCallback,
            *,
            logger: Callable[[str], None] | None = None,
    ) -> None:
        self._callback = callback
        self._logger = logger or (lambda _message: None)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="socket-inference")
        self._lock = threading.RLock()
        self._queues: dict[str, queue.Queue[bytes | None]] = {}
        self._closed_sessions: set[str] = set()
        self._closed = False

    def register(self, session_id: str) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError("inference coordinator is closed")
            if session_id in self._queues:
                return
            audio_queue: queue.Queue[bytes | None] = queue.Queue()
            self._queues[session_id] = audio_queue
            self._executor.submit(self._run, session_id, audio_queue)

    def enqueue(self, session_id: str, pcm: bytes) -> bool:
        """Enqueue without waiting for model inference or disk I/O."""
        with self._lock:
            audio_queue = self._queues.get(session_id)
            if audio_queue is None or session_id in self._closed_sessions or self._closed:
                return False
            audio_queue.put_nowait(bytes(pcm))
            return True

    def queue_depth(self, session_id: str) -> int:
        with self._lock:
            audio_queue = self._queues.get(session_id)
            return audio_queue.qsize() if audio_queue is not None else 0

    def wait_for_idle(self, session_id: str) -> None:
        """Wait for a session queue to drain; intended for deterministic tests."""
        with self._lock:
            audio_queue = self._queues.get(session_id)
        if audio_queue is not None:
            audio_queue.join()

    def close_session(self, session_id: str) -> None:
        """Stop a session worker after all chunks already queued are processed."""
        with self._lock:
            audio_queue = self._queues.get(session_id)
            if audio_queue is None or session_id in self._closed_sessions:
                return
            self._closed_sessions.add(session_id)
            audio_queue.put_nowait(None)

    def close(self, *, wait: bool = False) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            queues = list(self._queues.items())
            for session_id, audio_queue in queues:
                if session_id not in self._closed_sessions:
                    self._closed_sessions.add(session_id)
                    audio_queue.put_nowait(None)
        self._executor.shutdown(wait=wait, cancel_futures=not wait)

    def _run(self, session_id: str, audio_queue: queue.Queue[bytes | None]) -> None:
        while True:
            pcm = audio_queue.get()
            try:
                if pcm is None:
                    return
                try:
                    self._callback(session_id, pcm)
                except Exception as exc:  # the session records the model error
                    self._logger(
                        f"Socket inference worker failed for session {session_id}: "
                        f"{type(exc).__name__}"
                    )
            finally:
                audio_queue.task_done()


__all__ = ["InferenceCoordinator"]
