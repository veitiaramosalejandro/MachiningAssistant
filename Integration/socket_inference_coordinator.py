"""Run socket inference outside the real-time audio reception path.

Each ``aiMode=2`` session owns an ordered queue and a dedicated worker. Model
inference for one CNC therefore cannot occupy the worker of another CNC. The
model, disk output and result callback remain outside the public socket path.
"""
from __future__ import annotations

from queue import Queue
import threading
from typing import Any, Callable

InferenceCallback = Callable[[str, Any], None]


class InferenceCoordinator:
    """Process each active session in order without cross-session starvation."""

    def __init__(
            self,
            callback: InferenceCallback,
            *,
            logger: Callable[[str], None] | None = None,
    ) -> None:
        self._callback = callback
        self._logger = logger or (lambda _message: None)
        self._lock = threading.RLock()
        self._queues: dict[str, Queue[Any | None]] = {}
        self._workers: dict[str, threading.Thread] = {}
        self._closed_sessions: set[str] = set()
        self._closed = False

    def register(self, session_id: str) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError("inference coordinator is closed")
            if session_id in self._queues:
                return
            audio_queue: Queue[Any | None] = Queue()
            worker = threading.Thread(
                target=self._run_session,
                args=(session_id, audio_queue),
                name=f"socket-inference-{session_id[:8]}",
                daemon=True,
            )
            self._queues[session_id] = audio_queue
            self._workers[session_id] = worker
            worker.start()

    def enqueue(self, session_id: str, pcm: bytes, *, first_frame: int | None = None) -> bool:
        """Enqueue without waiting for model inference or disk I/O."""
        with self._lock:
            audio_queue = self._queues.get(session_id)
            if audio_queue is None or session_id in self._closed_sessions or self._closed:
                return False
            item: Any = bytes(pcm) if first_frame is None else {
                "pcm16le": bytes(pcm), "firstFrame": int(first_frame)
            }
            audio_queue.put_nowait(item)
            return True

    def queue_depth(self, session_id: str) -> int:
        with self._lock:
            audio_queue = self._queues.get(session_id)
            return audio_queue.qsize() if audio_queue is not None else 0

    def wait_for_idle(self, session_id: str) -> None:
        """Wait until all chunks currently queued for a session are handled."""
        with self._lock:
            audio_queue = self._queues.get(session_id)
        if audio_queue is not None:
            audio_queue.join()

    def close_session(self, session_id: str) -> None:
        """Drain the session queue and then stop its dedicated worker."""
        with self._lock:
            audio_queue = self._queues.get(session_id)
            if audio_queue is None or session_id in self._closed_sessions:
                return
            self._closed_sessions.add(session_id)
            # The sentinel is appended after already received audio, so stop
            # remains lossless.
            audio_queue.put_nowait(None)

    def close(self, *, wait: bool = False) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            workers = list(self._workers.values())
            for session_id, audio_queue in self._queues.items():
                if session_id not in self._closed_sessions:
                    self._closed_sessions.add(session_id)
                    audio_queue.put_nowait(None)
        if wait:
            for worker in workers:
                if worker is not threading.current_thread():
                    worker.join()

    def _run_session(self, session_id: str, audio_queue: Queue[Any | None]) -> None:
        try:
            while True:
                item = audio_queue.get()
                try:
                    if item is None:
                        return
                    try:
                        self._callback(session_id, item)
                    except Exception as exc:  # the session records the model error
                        self._logger(
                            f"Socket inference worker failed for session {session_id}: "
                            f"{type(exc).__name__}"
                        )
                finally:
                    audio_queue.task_done()
        finally:
            with self._lock:
                if self._queues.get(session_id) is audio_queue:
                    self._queues.pop(session_id, None)
                self._workers.pop(session_id, None)
                self._closed_sessions.discard(session_id)


__all__ = ["InferenceCoordinator"]
