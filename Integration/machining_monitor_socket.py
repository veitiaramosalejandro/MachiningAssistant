"""TLS socket server compatible with MachiningMonitor's Analyzer protocol.

MachiningMonitor opens the connection to the Analyzer.  This module exposes
the Python side as a small, reusable TLS server and deliberately keeps model
execution outside the transport layer.  Callbacks receive validated payloads
and return either a state string or an ``{"state": ...}`` dictionary.

Wire compatibility with ``MachiningMonitor.Contracts.SocketProtocol``:

* four-byte unsigned big-endian frame length;
* UTF-8 JSON envelope, protocol version 1;
* ``requestId`` correlation;
* maximum frame size of 1 MiB.
"""
from __future__ import annotations

import asyncio
import argparse
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime
import inspect
import json
import math
from pathlib import Path
import subprocess
import ssl
import sys
import time
from typing import Any, Final, TypeAlias
from urllib.parse import quote, urlsplit, urlunsplit
from uuid import UUID, uuid4


MAXIMUM_FRAME_BYTES: Final = 1024 * 1024
PROTOCOL_VERSION: Final = 1
ACCEPTED_MESSAGE_TYPE: Final = "analysis.accepted"
MODEL_SAMPLE_RATE_HZ: Final = 44100
MODEL_CHANNELS: Final = 2
MODEL_SAMPLE_BYTES: Final = 2
DEFAULT_AUDIO_CHUNK_MS: Final = 20
DEFAULT_FFMPEG: Final = "ffmpeg"
DEFAULT_MINIMUM_LABELED_WINDOWS: Final = 120
# RTSP shutdown must be bounded. A stalled FFmpeg/RTSP read must not leave the
# Analyzer protocol session permanently in ``stopping``.
AUDIO_STOP_TIMEOUT_SECONDS: Final = 3.0
AUDIO_STOP_CLEANUP_TIMEOUT_SECONDS: Final = 1.0
PROJECT_ROOT: Final = Path(__file__).resolve().parents[1]
DEFAULT_CERTIFICATE: Final = PROJECT_ROOT / "certs" / "machining-assistant-analyzer.crt"
DEFAULT_PRIVATE_KEY: Final = PROJECT_ROOT / "certs" / "machining-assistant-analyzer.key"

Payload: TypeAlias = dict[str, Any]
HandlerResult: TypeAlias = str | Payload
MessageHandler: TypeAlias = Callable[[Payload], HandlerResult | Awaitable[HandlerResult]]
AudioChunkHandler: TypeAlias = Callable[[Payload], None | Awaitable[None]]
ResponseHandler: TypeAlias = Callable[[Payload], None | Awaitable[None]]
UnknownStopHandler: TypeAlias = Callable[[Payload], HandlerResult | Awaitable[HandlerResult]]


class _SocketRequestError(ValueError):
    """A deterministic request rejection safe to expose in diagnostics."""

    def __init__(self, category: str, reason: str) -> None:
        super().__init__(reason)
        self.category = category
        self.reason = reason


class _SocketHandlerError(RuntimeError):
    """An application callback failed after protocol validation succeeded."""

    def __init__(self, handler_type: str, exception_type: str) -> None:
        super().__init__(handler_type)
        self.handler_type = handler_type
        self.exception_type = exception_type


def _audio_source_url(url: str, username: str, password: str) -> str:
    """Add credentials only to the child FFmpeg command, never to logs."""
    parsed = urlsplit(url)
    host = parsed.hostname or ""
    if parsed.port:
        host += f":{parsed.port}"
    user_info = f"{quote(username, safe='')}:{quote(password, safe='')}@"
    return urlunsplit((parsed.scheme, user_info + host, parsed.path, parsed.query, ""))


def _public_audio_url(url: str) -> str:
    parsed = urlsplit(url)
    host = parsed.hostname or "<invalid-host>"
    if parsed.port:
        host += f":{parsed.port}"
    return urlunsplit((parsed.scheme, host, parsed.path, parsed.query, ""))


class _AudioStreamWorker:
    """Read one RTSP source and emit model-compatible PCM chunks."""

    def __init__(
        self,
        *,
        session_id: str,
        url: str,
        username: str,
        password: str,
        ffmpeg: str,
        transport: str,
        chunk_ms: int,
        context_provider: Callable[[], Payload],
        on_audio: AudioChunkHandler | None,
        logger: Callable[[str], None],
    ) -> None:
        if transport not in {"tcp", "udp"}:
            raise ValueError("audio transport must be tcp or udp")
        if chunk_ms <= 0:
            raise ValueError("audio chunk duration must be positive")
        self.session_id = session_id
        self.url = url
        self.username = username
        self.password = password
        self.ffmpeg = ffmpeg
        self.transport = transport
        self.chunk_frames = max(1, round(MODEL_SAMPLE_RATE_HZ * chunk_ms / 1000))
        self.chunk_bytes = self.chunk_frames * MODEL_CHANNELS * MODEL_SAMPLE_BYTES
        self.context_provider = context_provider
        self.on_audio = on_audio
        self.logger = logger
        self.ready = asyncio.Event()
        self._stop = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._process: asyncio.subprocess.Process | None = None
        self.frames_emitted = 0
        self._receiving = False

    @property
    def is_receiving(self) -> bool:
        return self._receiving and not self._stop.is_set()

    async def start(self) -> None:
        if self._task is not None:
            raise RuntimeError("audio worker is already running")
        self._task = asyncio.create_task(self._run(), name=f"rtsp-audio-{self.session_id}")

    async def wait_ready(self, timeout: float = 3.0) -> None:
        await asyncio.wait_for(self.ready.wait(), timeout=timeout)

    async def stop(self) -> None:
        """Stop the RTSP worker without allowing it to block session finalization."""
        self._stop.set()
        process = self._process
        if process is not None and process.returncode is None:
            process.terminate()
        task = self._task
        if task is None:
            return
        try:
            await asyncio.wait_for(asyncio.shield(task), AUDIO_STOP_TIMEOUT_SECONDS)
        except asyncio.TimeoutError:
            # A blocked stdout read or RTSP teardown must not hold analysis.stop
            # forever. Kill the child and cancel the reader task; the session
            # finalizer can then persist its stopped state and release the slot.
            process = self._process or process
            if process is not None and process.returncode is None:
                process.kill()
            task.cancel()
            cleanup = asyncio.gather(task, return_exceptions=True)
            try:
                await asyncio.wait_for(
                    asyncio.shield(cleanup), AUDIO_STOP_CLEANUP_TIMEOUT_SECONDS
                )
            except asyncio.TimeoutError:
                # The child has already been killed and the protocol must not
                # wait forever for a broken RTSP reader to acknowledge cancel.
                self.logger(
                    f"RTSP audio session {self.session_id} cleanup exceeded "
                    f"{AUDIO_STOP_CLEANUP_TIMEOUT_SECONDS:g}s; continuing finalization"
                )
            self.logger(
                f"RTSP audio session {self.session_id} did not stop within "
                f"{AUDIO_STOP_TIMEOUT_SECONDS:g}s; worker cancelled"
            )
        except asyncio.CancelledError:
            task.cancel()
            cleanup = asyncio.gather(task, return_exceptions=True)
            try:
                await asyncio.wait_for(
                    asyncio.shield(cleanup), AUDIO_STOP_CLEANUP_TIMEOUT_SECONDS
                )
            except asyncio.TimeoutError:
                self.logger(
                    f"RTSP audio session {self.session_id} cleanup cancelled after "
                    f"{AUDIO_STOP_CLEANUP_TIMEOUT_SECONDS:g}s"
                )
            raise
        finally:
            self._task = None

    async def _run(self) -> None:
        while not self._stop.is_set():
            process: asyncio.subprocess.Process | None = None
            stderr_task: asyncio.Task[bytes] | None = None
            try:
                command = [
                    self.ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
                    "-rtsp_transport", self.transport, "-timeout", "2000000",
                    "-probesize", "32768", "-analyzeduration", "100000",
                    "-i", _audio_source_url(self.url, self.username, self.password),
                    "-vn", "-f", "s16le", "-acodec", "pcm_s16le",
                    "-ar", str(MODEL_SAMPLE_RATE_HZ), "-ac", str(MODEL_CHANNELS), "pipe:1",
                ]
                process = await asyncio.create_subprocess_exec(
                    *command,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                self._process = process
                assert process.stdout is not None
                assert process.stderr is not None
                stderr_task = asyncio.create_task(process.stderr.read())
                pending = b""
                while not self._stop.is_set():
                    chunk = await process.stdout.read(self.chunk_bytes)
                    if not chunk:
                        break
                    pending += chunk
                    complete = len(pending) - (len(pending) % (MODEL_CHANNELS * MODEL_SAMPLE_BYTES))
                    while complete >= self.chunk_bytes:
                        pcm = pending[:self.chunk_bytes]
                        pending = pending[self.chunk_bytes:]
                        first_frame = self.frames_emitted
                        self.frames_emitted += self.chunk_frames
                        self._receiving = True
                        self.ready.set()
                        if self.on_audio is not None:
                            result = self.on_audio({
                                "sessionId": self.session_id,
                                "pcm16le": pcm,
                                "sampleRateHz": MODEL_SAMPLE_RATE_HZ,
                                "channelCount": MODEL_CHANNELS,
                                "firstFrame": first_frame,
                                "positionSeconds": first_frame / MODEL_SAMPLE_RATE_HZ,
                                "context": self.context_provider(),
                            })
                            if inspect.isawaitable(result):
                                await result
                        complete = len(pending) - (len(pending) % (MODEL_CHANNELS * MODEL_SAMPLE_BYTES))
                await process.wait()
                error = (await stderr_task).decode("utf-8", errors="replace").strip() if stderr_task else ""
                if error and not self._stop.is_set():
                    self.logger(
                        f"RTSP audio session {self.session_id} ended for {_public_audio_url(self.url)}: "
                        f"{error.replace(_audio_source_url(self.url, self.username, self.password), _public_audio_url(self.url))[-500:]}"
                    )
            except asyncio.CancelledError:
                raise
            except (OSError, RuntimeError) as exc:
                if not self._stop.is_set():
                    self.logger(f"RTSP audio session {self.session_id} unavailable: {type(exc).__name__}")
            except Exception as exc:
                if not self._stop.is_set():
                    self.logger(f"RTSP audio session {self.session_id} failed: {type(exc).__name__}")
            finally:
                self._receiving = False
                self._process = None
                if process is not None and process.returncode is None:
                    process.kill()
                    await process.wait()
                if stderr_task is not None and not stderr_task.done():
                    stderr_task.cancel()
            if not self._stop.is_set():
                try:
                    await asyncio.wait_for(self._stop.wait(), timeout=0.25)
                except asyncio.TimeoutError:
                    pass


@dataclass
class _AnalysisSession:
    start: Payload
    state: str
    lease_deadline: float
    sequence: int = 0
    last_data: str | None = None
    last_request_id: str | None = None
    latest_context: Payload | None = None
    latest_message: Payload | None = None
    initial_contexts: dict[str, str] = field(default_factory=dict)
    audio: _AudioStreamWorker | None = None
    stopping: bool = False


@dataclass(frozen=True, slots=True)
class ReceivedAnalysisData:
    """Typed representation of one ``analysis.data`` payload."""

    session_id: str
    sequence: int
    kind: str
    data: Payload
    position_seconds: float
    ai_mode: int

    @classmethod
    def from_payload(cls, payload: Payload) -> "ReceivedAnalysisData":
        normalized = _validate_data(payload)
        position = normalized.get("positionSeconds", 0)
        return cls(
            session_id=normalized["sessionId"],
            sequence=normalized["sequence"],
            kind=normalized["kind"],
            data=dict(normalized["data"]),
            position_seconds=float(position),
            ai_mode=normalized["aiMode"],
        )

    @property
    def context(self) -> Payload | None:
        value = self.data.get("Context", self.data.get("context"))
        if isinstance(value, dict):
            return value
        # MachiningMonitor sends the complete MachiningContext directly in
        # analysis.data; older bridge payloads wrapped it in Context.
        return self.data if self.kind == "context" else None

    @property
    def events(self) -> tuple[Payload, ...]:
        value = self.data.get("Events", self.data.get("events"))
        if not isinstance(value, list):
            return ()
        return tuple(item for item in value if isinstance(item, dict))

    @property
    def message(self) -> Payload | None:
        value = self.data.get("Message", self.data.get("message"))
        return value if isinstance(value, dict) else None

    def to_payload(self) -> Payload:
        return {
            "sessionId": self.session_id,
            "sequence": self.sequence,
            "kind": self.kind,
            "data": self.data,
            "positionSeconds": self.position_seconds,
            "aiMode": self.ai_mode,
        }


@dataclass(frozen=True, slots=True)
class ReceivedSocketMessage:
    """Typed representation of the complete framed socket JSON envelope."""

    message_type: str
    request_id: str
    payload: Payload
    version: int

    @classmethod
    def from_mapping(cls, message: Payload) -> "ReceivedSocketMessage":
        _reject_unknown_fields(message, {"type", "requestId", "payload", "version"}, "socket message")
        if message.get("version") != PROTOCOL_VERSION:
            raise ValueError("unsupported TCP protocol version")
        message_type = message.get("type")
        if not isinstance(message_type, str) or not 0 < len(message_type) <= 64:
            raise ValueError("message type must contain 1..64 characters")
        request_id = message.get("requestId")
        _uuid(request_id, "requestId")
        return cls(
            message_type=message_type,
            request_id=request_id if isinstance(request_id, str) else str(request_id),
            payload=_require_object(message.get("payload"), "payload"),
            version=PROTOCOL_VERSION,
        )


def _require_object(value: Any, name: str) -> Payload:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    return value


def _uuid(value: Any, field: str, *, allow_empty: bool = False) -> str:
    try:
        parsed = UUID(str(value))
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a UUID") from exc
    if not allow_empty and parsed.int == 0:
        raise ValueError(f"{field} must not be empty")
    return str(parsed)


def _validate_ai_mode(value: Any, field: str = "aiMode") -> int:
    # AIMode is serialized by MachiningMonitor as a numeric enum:
    # None=0, Learn=1, Automatic=2, AnalyzeOnly=3.
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 3:
        raise ValueError(f"{field} must be a numeric AIMode between 0 and 3")
    return value


def encode_message(message_type: str, request_id: str | UUID, payload: Payload) -> bytes:
    """Encode one MachiningMonitor-compatible length-prefixed JSON frame."""
    if not message_type or len(message_type) > 64:
        raise ValueError("message type must contain 1..64 characters")
    request = str(request_id)
    _uuid(request, "requestId")
    body = json.dumps(
        {
            "type": message_type,
            "requestId": request,
            "payload": _require_object(payload, "payload"),
            "version": PROTOCOL_VERSION,
        },
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    if len(body) == 0 or len(body) > MAXIMUM_FRAME_BYTES:
        raise ValueError("TCP frame exceeds the 1 MiB maximum")
    return len(body).to_bytes(4, "big") + body


async def read_message(reader: asyncio.StreamReader) -> dict[str, Any]:
    """Read, size-check and validate one complete protocol frame."""
    header = await reader.readexactly(4)
    size = int.from_bytes(header, "big")
    if size == 0 or size > MAXIMUM_FRAME_BYTES:
        raise ValueError("invalid TCP frame length")
    raw = await reader.readexactly(size)
    try:
        message = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid UTF-8 JSON envelope") from exc
    typed_message = ReceivedSocketMessage.from_mapping(_require_object(message, "message"))
    return {
        "type": typed_message.message_type,
        "requestId": typed_message.request_id,
        "payload": typed_message.payload,
        "version": typed_message.version,
    }

def _redact_for_log(value: Any) -> Any:
    """Keep protocol diagnostics useful without printing credentials or secrets."""
    if isinstance(value, dict):
        safe: dict[str, Any] = {}
        for key, item in value.items():
            normalized = str(key).casefold().replace("_", "")
            if any(marker in normalized for marker in ("password", "secret", "token", "apikey", "privatekey", "credential")):
                safe[str(key)] = "[redacted]"
            else:
                safe[str(key)] = _redact_for_log(item)
        return safe
    if isinstance(value, list):
        return [_redact_for_log(item) for item in value]
    return value


def _validate_start(payload: Payload) -> Payload:
    result = dict(payload)
    _reject_unknown_fields(
        result,
        {"sessionId", "url", "username", "password", "machineId", "origin", "executionId", "leaseSeconds", "waitForAudio", "aiMode"},
        "analysis.start",
    )
    result["sessionId"] = _uuid(result.get("sessionId"), "sessionId")
    url = result.get("url")
    if not isinstance(url, str) or len(url) > 4096:
        raise ValueError("url must be a valid RTSP URL")
    parsed = urlsplit(url)
    try:
        parsed.port
    except ValueError as exc:
        raise ValueError("url contains an invalid port") from exc
    if parsed.scheme.lower() not in {"rtsp", "rtsps"} or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("url must be RTSP/RTSPS without embedded credentials")
    if not isinstance(result.get("username"), str) or not isinstance(result.get("password"), str):
        raise ValueError("username and password are required strings")
    if len(result["username"]) > 1024 or len(result["password"]) > 4096:
        raise ValueError("RTSP credentials exceed the allowed size")
    origin = result.get("origin", "Driver")
    if origin not in {"Driver", "RecordingManager"}:
        raise ValueError("origin is invalid")
    lease = result.get("leaseSeconds", 20)
    if isinstance(lease, bool) or not isinstance(lease, int) or not 5 <= lease <= 60:
        raise ValueError("leaseSeconds must be between 5 and 60")
    result["leaseSeconds"] = lease
    wait_for_audio = result.get("waitForAudio", False)
    if not isinstance(wait_for_audio, bool):
        raise ValueError("waitForAudio must be a boolean")
    result["waitForAudio"] = wait_for_audio
    if result.get("machineId") is not None:
        result["machineId"] = _uuid(result["machineId"], "machineId", allow_empty=True)
    if result.get("executionId") is not None and not isinstance(result["executionId"], str):
        raise ValueError("executionId must be a string or null")
    result["aiMode"] = _validate_ai_mode(result.get("aiMode", 1))
    return result


def _validate_session_payload(
    payload: Payload,
    field: str = "sessionId",
    allowed_fields: set[str] | None = None,
) -> Payload:
    result = dict(payload)
    _reject_unknown_fields(result, allowed_fields or {field}, "analysis session command")
    result[field] = _uuid(result.get(field), field)
    return result


def _validate_data(payload: Payload) -> Payload:
    result = _validate_session_payload(
        payload,
        allowed_fields={"sessionId", "sequence", "kind", "data", "positionSeconds", "aiMode"},
    )
    sequence = result.get("sequence")
    if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 1:
        raise ValueError("sequence must be a positive integer")
    if result.get("kind") not in {"context", "event", "playback"}:
        raise ValueError("kind is invalid")
    position = result.get("positionSeconds", 0)
    if isinstance(position, bool) or not isinstance(position, (int, float)) or not math.isfinite(position) or position < 0:
        raise ValueError("positionSeconds must be non-negative")
    if "data" not in result:
        raise ValueError("data is required")
    if not isinstance(result["data"], dict):
        raise ValueError("data must be an object")
    result["aiMode"] = _validate_ai_mode(result.get("aiMode", 1))
    return result


def _validate_initial_context(payload: Payload) -> Payload:
    result = dict(payload)
    _reject_unknown_fields(
        result,
        {"sessionId", "revisionId", "context", "receivedAtUtc", "aiMode"},
        "analysis.initialContext",
    )
    result["sessionId"] = _uuid(result.get("sessionId"), "sessionId")
    result["revisionId"] = _uuid(result.get("revisionId"), "revisionId")
    if not isinstance(result.get("context"), dict):
        raise ValueError("context must be an object")
    received_at = result.get("receivedAtUtc")
    if not isinstance(received_at, str) or not received_at or len(received_at) > 128:
        raise ValueError("receivedAtUtc must be a non-empty ISO-8601 string")
    try:
        parsed_received_at = received_at[:-1] + "+00:00" if received_at.endswith(("Z", "z")) else received_at
        datetime.fromisoformat(parsed_received_at)
    except ValueError as exc:
        raise ValueError("receivedAtUtc must be a non-empty ISO-8601 string") from exc
    result["aiMode"] = _validate_ai_mode(result.get("aiMode", 1))
    return result


def _validate_machine_list(payload: Payload) -> Payload:
    result = dict(payload)
    _reject_unknown_fields(result, {"machines"}, "analysis.machineList")
    machines = result.get("machines")
    if not isinstance(machines, list):
        raise ValueError("machines must be an array")
    normalized: list[Payload] = []
    for machine in machines:
        if not isinstance(machine, dict):
            raise ValueError("machineList entries must be objects")
        _reject_unknown_fields(machine, {"machineId", "machineName", "aiMode", "playbackAIMode"}, "machineList entry")
        item = dict(machine)
        item["machineId"] = _uuid(item.get("machineId"), "machineId")
        if not isinstance(item.get("machineName"), str) or not item["machineName"] or len(item["machineName"]) > 4096:
            raise ValueError("machineName must be a non-empty string")
        if "aiMode" in item and item["aiMode"] is not None:
            item["aiMode"] = _validate_ai_mode(item["aiMode"], "aiMode")
        if "playbackAIMode" in item and item["playbackAIMode"] is not None:
            item["playbackAIMode"] = _validate_ai_mode(item["playbackAIMode"], "playbackAIMode")
        normalized.append(item)
    result["machines"] = normalized
    return result


def _reject_unknown_fields(payload: Payload, allowed: set[str], name: str) -> None:
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise ValueError(f"{name} contains unsupported fields: {', '.join(unknown)}")


class MachiningMonitorSocketServer:
    """TLS Analyzer endpoint consumed by MachiningMonitor.

    The callbacks are intentionally application-level.  They must not block
    the event loop; use an executor or an async queue for model inference.
    The default handlers acknowledge the protocol without claiming that audio
    or model inference succeeded.
    """

    def __init__(
        self,
        *,
        host: str = "0.0.0.0",
        port: int = 7444,
        certificate_file: str | Path,
        private_key_file: str | Path | None = None,
        on_start: MessageHandler | None = None,
        on_data: MessageHandler | None = None,
        on_stop: MessageHandler | None = None,
        on_heartbeat: MessageHandler | None = None,
        on_initial_context: MessageHandler | None = None,
        on_machine_list: MessageHandler | None = None,
        on_audio: AudioChunkHandler | None = None,
        on_response: ResponseHandler | None = None,
        on_unknown_stop: UnknownStopHandler | None = None,
        ffmpeg: str = DEFAULT_FFMPEG,
        audio_transport: str = "tcp",
        audio_chunk_ms: int = DEFAULT_AUDIO_CHUNK_MS,
        logger: Callable[[str], None] | None = None,
    ) -> None:
        if not 1 <= port <= 65535:
            raise ValueError("port must be between 1 and 65535")
        self.host = host
        self.port = port
        self.certificate_file = Path(certificate_file).expanduser().resolve()
        self.private_key_file = Path(private_key_file).expanduser().resolve() if private_key_file else None
        self._handlers = {
            "analysis.start": on_start,
            "analysis.data": on_data,
            "analysis.stop": on_stop,
            "analysis.heartbeat": on_heartbeat,
            "analysis.initialContext": on_initial_context,
            "analysis.machineList": on_machine_list,
        }
        self._on_audio = on_audio
        self._on_response = on_response
        self._on_unknown_stop = on_unknown_stop
        self._ffmpeg = ffmpeg
        self._audio_transport = audio_transport
        self._audio_chunk_ms = audio_chunk_ms
        self._logger = logger or (lambda message: None)
        self._server: asyncio.AbstractServer | None = None
        self._connections: set[asyncio.Task[None]] = set()
        self._sessions: dict[str, _AnalysisSession] = {}
        self._ended_sessions: set[str] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._session_writers: dict[str, asyncio.StreamWriter] = {}
        self._writer_locks: dict[int, asyncio.Lock] = {}

    def _ssl_context(self) -> ssl.SSLContext:
        if not self.certificate_file.is_file():
            raise FileNotFoundError(f"TLS certificate not found: {self.certificate_file}")
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.load_cert_chain(str(self.certificate_file), str(self.private_key_file) if self.private_key_file else None)
        return context

    async def start(self) -> None:
        """Bind the TLS listener.  Raises if the port cannot be bound."""
        if self._server is not None:
            raise RuntimeError("server is already running")
        self._loop = asyncio.get_running_loop()
        self._server = await asyncio.start_server(
            self._handle_client,
            host=self.host,
            port=self.port,
            ssl=self._ssl_context(),
            limit=MAXIMUM_FRAME_BYTES + 4,
        )
        self._logger(f"MachiningMonitor Analyzer socket listening on {self.host}:{self.port}")

    async def serve_forever(self) -> None:
        if self._server is None:
            await self.start()
        assert self._server is not None
        async with self._server:
            await self._server.serve_forever()

    async def stop(self) -> None:
        server, self._server = self._server, None
        if server is not None:
            server.close()
            await server.wait_closed()
        tasks = tuple(self._connections)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        for session in tuple(self._sessions.values()):
            if session.audio is not None:
                await session.audio.stop()
        self._sessions.clear()
        self._ended_sessions.clear()
        self._session_writers.clear()
        self._writer_locks.clear()
        self._loop = None

    def publish_result_from_thread(self, payload: Payload) -> None:
        """Schedule an ``analysis.result`` frame without blocking inference."""
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        future = asyncio.run_coroutine_threadsafe(self._publish_result(payload), loop)
        future.add_done_callback(self._result_publish_done)

    async def _notify_response(
        self,
        message_type: str,
        request_id: str,
        payload: Payload,
        *,
        status: str = "sent",
    ) -> None:
        if self._on_response is None:
            return
        try:
            result = self._on_response({
                "type": message_type,
                "requestId": request_id,
                "payload": payload,
                "status": status,
            })
            if inspect.isawaitable(result):
                await result
        except Exception as exc:
            # Observability must never terminate the socket connection.
            self._logger(f"Analyzer response log failed: {type(exc).__name__}")

    def _result_publish_done(self, future: Any) -> None:
        try:
            future.result()
        except (ConnectionError, OSError, RuntimeError) as exc:
            self._logger(f"Analyzer result delivery failed: {type(exc).__name__}")

    async def _publish_result(self, payload: Payload) -> None:
        session_id = payload.get("sessionId")
        if not isinstance(session_id, str):
            return
        writer = self._session_writers.get(session_id)
        if writer is None:
            return
        response = dict(payload)
        response.setdefault("state", "result")
        session = self._sessions.get(session_id)
        request_id = response.get("requestId")
        if not isinstance(request_id, str) and session is not None:
            request_id = session.last_request_id
        if not isinstance(request_id, str):
            request_id = str(uuid4())
        response.setdefault("requestId", request_id)
        await self._write_frame(writer, encode_message("analysis.result", request_id, response))
        await self._notify_response("analysis.result", request_id, response)

    async def _write_frame(self, writer: asyncio.StreamWriter, frame: bytes) -> None:
        lock = self._writer_locks.setdefault(id(writer), asyncio.Lock())
        async with lock:
            writer.write(frame)
            await writer.drain()

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        if task is not None:
            self._connections.add(task)
        try:
            while True:
                message: dict[str, Any] | None = None
                try:
                    message = await read_message(reader)
                except asyncio.IncompleteReadError as exc:
                    if exc.partial:
                        self._log_request(None, result="disconnected", reason="incomplete_frame")
                    break
                except (ConnectionError, OSError, ValueError, json.JSONDecodeError) as exc:
                    self._log_request(None, result="rejected", reason=self._safe_protocol_reason(exc))
                    break

                try:
                    session_id = message["payload"].get("sessionId")
                    session = self._sessions.get(session_id) if isinstance(session_id, str) else None
                    if session is not None and message["type"] in {
                        "analysis.data", "analysis.initialContext", "analysis.heartbeat"
                    }:
                        session.last_request_id = message["requestId"]
                    if message["type"] == "analysis.start" and isinstance(message["payload"].get("sessionId"), str):
                        # Register before starting the RTSP task so a very fast
                        # first window can still publish its aiMode=2 result.
                        self._session_writers[message["payload"]["sessionId"]] = writer
                    response = await self._dispatch(message["type"], message["payload"])
                    if message["type"] == "analysis.start":
                        session = self._sessions.get(message["payload"].get("sessionId"))
                        if session is not None:
                            session.last_request_id = message["requestId"]
                except _SocketRequestError as exc:
                    self._log_request(message, result="rejected", reason=exc.category)
                    break
                except _SocketHandlerError as exc:
                    self._log_request(
                        message,
                        result="error",
                        reason=f"handler_{exc.handler_type}_{exc.exception_type}",
                    )
                    break
                except ValueError:
                    self._log_request(message, result="rejected", reason="validation_error")
                    break
                except Exception as exc:
                    self._log_request(message, result="error", reason=f"internal_{type(exc).__name__}")
                    break

                try:
                    await self._write_frame(writer, encode_message(ACCEPTED_MESSAGE_TYPE, message["requestId"], response))
                    await self._notify_response(
                        ACCEPTED_MESSAGE_TYPE,
                        message["requestId"],
                        response,
                    )
                except (ConnectionError, OSError):
                    self._log_request(message, result="disconnected", reason="response_write_failed")
                    break
                self._log_request(message, result="accepted", reason=str(response.get("state", "accepted")))
                if message["type"] == "analysis.stop":
                    self._session_writers.pop(message["payload"]["sessionId"], None)
        except asyncio.IncompleteReadError as exc:
            if exc.partial:
                self._log_request(None, result="disconnected", reason="incomplete_frame")
        except asyncio.CancelledError:
            raise
        except (ConnectionError, OSError) as exc:
            self._log_request(None, result="disconnected", reason=self._safe_protocol_reason(exc))
        finally:
            for session_id, mapped_writer in tuple(self._session_writers.items()):
                if mapped_writer is writer:
                    self._session_writers.pop(session_id, None)
            self._writer_locks.pop(id(writer), None)
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass
            if task is not None:
                self._connections.discard(task)

    def _log_request(self, message: Payload | None, *, result: str, reason: str) -> None:
        message_type = message.get("type", "-") if isinstance(message, dict) else "-"
        request_id = message.get("requestId", "-") if isinstance(message, dict) else "-"
        payload = message.get("payload") if isinstance(message, dict) else None
        session_id = payload.get("sessionId", "-") if isinstance(payload, dict) else "-"
        revision_id = payload.get("revisionId", "-") if isinstance(payload, dict) else "-"
        if result == "accepted" and message_type not in {
            "analysis.start",
            "analysis.initialContext",
            "analysis.data",
            "analysis.machineList",
            "analysis.stop",
        }:
            return
        if result != "accepted":
            self._logger(
                "Analyzer request "
                f"type={message_type} requestId={request_id} sessionId={session_id} "
                f"revisionId={revision_id} result={result} reason={reason}"
            )

    @staticmethod
    def _safe_protocol_reason(exc: BaseException) -> str:
        if isinstance(exc, asyncio.IncompleteReadError):
            return "incomplete_frame"
        if isinstance(exc, json.JSONDecodeError):
            return "invalid_json"
        if isinstance(exc, UnicodeDecodeError):
            return "invalid_utf8"
        if isinstance(exc, ValueError):
            return "invalid_frame"
        return "tls_or_transport_error"

    async def _dispatch(self, message_type: str, payload: Payload) -> Payload:
        await self._expire_sessions()
        if message_type == "analysis.ping":
            return {"sessionId": str(UUID(int=0)), "state": "ready", "capabilities": ["machineList"]}
        if message_type == "analysis.start":
            payload = _validate_start(payload)
            return await self._start_session(payload)
        elif message_type == "analysis.initialContext":
            payload = _validate_initial_context(payload)
            return await self._initial_context_session(payload)
        elif message_type == "analysis.data":
            payload = _validate_data(payload)
            return await self._data_session(payload)
        elif message_type == "analysis.machineList":
            payload = _validate_machine_list(payload)
            return await self._call_global_handler("analysis.machineList", payload, "machineListAccepted")
        elif message_type in {"analysis.stop", "analysis.heartbeat"}:
            payload = _validate_session_payload(payload)
            if message_type == "analysis.stop":
                return await self._stop_session(payload)
            return await self._heartbeat_session(payload)
        else:
            raise ValueError(f"unknown analyzer command: {message_type}")

    async def _call_handler(self, message_type: str, payload: Payload, default_state: str) -> Payload:
        handler = self._handlers[message_type]
        if handler is None:
            return {"sessionId": payload["sessionId"], "state": default_state}
        try:
            result = handler(payload)
            if inspect.isawaitable(result):
                result = await result
        except Exception as exc:
            raise _SocketHandlerError(message_type, type(exc).__name__) from exc
        if isinstance(result, str):
            return {"sessionId": payload["sessionId"], "state": result}
        result = _require_object(result, "handler result")
        response = dict(result)
        response.setdefault("sessionId", payload["sessionId"])
        if not isinstance(response.get("state"), str) or not response["state"]:
            raise ValueError("handler result must contain a non-empty state")
        return response

    async def _call_global_handler(self, message_type: str, payload: Payload, default_state: str) -> Payload:
        handler = self._handlers[message_type]
        if handler is None:
            return {"sessionId": str(UUID(int=0)), "state": default_state}
        try:
            result = handler(payload)
            if inspect.isawaitable(result):
                result = await result
        except Exception as exc:
            raise _SocketHandlerError(message_type, type(exc).__name__) from exc
        if isinstance(result, str):
            return {"sessionId": str(UUID(int=0)), "state": result}
        result = _require_object(result, "handler result")
        response = dict(result)
        response.setdefault("sessionId", str(UUID(int=0)))
        if not isinstance(response.get("state"), str) or not response["state"]:
            raise ValueError("handler result must contain a non-empty state")
        return response

    async def _start_session(self, payload: Payload) -> Payload:
        session_id = payload["sessionId"]
        existing = self._sessions.get(session_id)
        if existing is not None:
            if existing.start != payload:
                raise ValueError("session identity conflict")
            existing.lease_deadline = time.monotonic() + payload["leaseSeconds"]
            return {"sessionId": session_id, "state": existing.state}
        if session_id in self._ended_sessions:
            raise ValueError("session already ended; create a new session")
        if len(self._sessions) >= 128:
            raise ValueError("analysis session limit reached")
        response = await self._call_handler("analysis.start", payload, "accepted")
        state = response["state"]
        session = _AnalysisSession(
            start=dict(payload),
            state=state,
            lease_deadline=time.monotonic() + payload["leaseSeconds"],
        )
        if payload["aiMode"] != 0:
            session.audio = _AudioStreamWorker(
                session_id=session_id,
                url=payload["url"],
                username=payload["username"],
                password=payload["password"],
                ffmpeg=self._ffmpeg,
                transport=self._audio_transport,
                chunk_ms=self._audio_chunk_ms,
                context_provider=lambda: session.latest_context or {},
                on_audio=self._on_audio,
                logger=self._logger,
            )
        self._sessions[session_id] = session
        try:
            if session.audio is not None:
                await session.audio.start()
            if payload["waitForAudio"] and session.audio is not None:
                await session.audio.wait_ready()
                response = {**response, "state": "audioReady"}
        except Exception:
            self._sessions.pop(session_id, None)
            if session.audio is not None:
                await session.audio.stop()
            raise
        return response

    async def _data_session(self, payload: Payload) -> Payload:
        session_id = payload["sessionId"]
        session = self._sessions.get(session_id)
        if session is None:
            raise _SocketRequestError("session_unknown", "unknown session")
        received = ReceivedAnalysisData.from_payload(payload)
        payload = received.to_payload()
        serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        sequence = received.sequence
        if sequence < session.sequence or (sequence == session.sequence and serialized != session.last_data):
            raise ValueError("out of order or conflicting data")
        if sequence > session.sequence:
            session.sequence = sequence
            session.last_data = serialized
        if received.context is not None:
            session.latest_context = received.context
        if received.message is not None:
            session.latest_message = received.message
        session.lease_deadline = time.monotonic() + session.start["leaseSeconds"]
        default_state = "dataAccepted" if session.audio and session.audio.is_receiving else "audioReconnecting"
        return await self._call_handler("analysis.data", payload, default_state)

    async def _initial_context_session(self, payload: Payload) -> Payload:
        session_id = payload["sessionId"]
        session = self._sessions.get(session_id)
        if session is None:
            raise _SocketRequestError("session_unknown", "unknown session")
        revision_id = payload["revisionId"]
        serialized = json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
            allow_nan=False,
        )
        previous = session.initial_contexts.get(revision_id)
        if previous is not None and previous != serialized:
            raise _SocketRequestError("revision_conflict", "conflicting initial context revision")
        if previous is None:
            response = await self._call_handler("analysis.initialContext", payload, "initialContextAccepted")
            session.initial_contexts[revision_id] = serialized
        else:
            response = {"sessionId": session_id, "state": "initialContextAccepted"}
        session.lease_deadline = time.monotonic() + session.start["leaseSeconds"]
        return response

    async def _heartbeat_session(self, payload: Payload) -> Payload:
        session = self._sessions.get(payload["sessionId"])
        if session is None:
            raise _SocketRequestError("session_unknown", "unknown session")
        session.lease_deadline = time.monotonic() + session.start["leaseSeconds"]
        return await self._call_handler("analysis.heartbeat", payload, "alive")

    async def _stop_session(self, payload: Payload) -> Payload:
        session_id = payload["sessionId"]
        session = self._sessions.get(session_id)
        if session is None:
            if session_id in self._ended_sessions:
                return {"sessionId": session_id, "state": "alreadyStopped"}
            if self._on_unknown_stop is not None:
                try:
                    result = self._on_unknown_stop(payload)
                    if inspect.isawaitable(result):
                        result = await result
                except Exception as exc:
                    raise _SocketHandlerError("analysis.stop.recovery", type(exc).__name__) from exc
                if isinstance(result, str):
                    return {"sessionId": session_id, "state": result}
                response = _require_object(result, "unknown stop handler result")
                response = dict(response)
                response.setdefault("sessionId", session_id)
                if not isinstance(response.get("state"), str) or not response["state"]:
                    raise ValueError("unknown stop handler result must contain a non-empty state")
                return response
            raise _SocketRequestError("session_unknown", "unknown session")
        if session.stopping:
            return {"sessionId": session_id, "state": "stopping"}
        session.stopping = True
        try:
            if session.audio is not None:
                await session.audio.stop()
            response = await self._call_handler("analysis.stop", payload, "stopped")
        except Exception:
            # Keep the session available for a retry if finalization failed.
            # The persisted bridge state is therefore not orphaned by a
            # transient trainer or transport error.
            session.stopping = False
            raise
        else:
            self._sessions.pop(session_id, None)
            self._ended_sessions.add(session_id)
            if len(self._ended_sessions) > 10000:
                self._ended_sessions.clear()
            return response

    async def _expire_sessions(self) -> None:
        now = time.monotonic()
        expired = [
            session_id for session_id, session in self._sessions.items()
            if session.lease_deadline <= now and not session.stopping
        ]
        for session_id in expired:
            try:
                await self._stop_session({"sessionId": session_id})
            except Exception as exc:
                self._logger(f"Analyzer session {session_id} expired: {exc}")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MachiningMonitor Analyzer TLS socket server")
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Local bind address; 0.0.0.0 accepts connections on localhost and all network interfaces",
    )
    parser.add_argument("--port", type=int, default=7444, help="TLS socket port")
    parser.add_argument("--ffmpeg", default=DEFAULT_FFMPEG, help="FFmpeg executable used for each RTSP session")
    parser.add_argument("--audio-transport", choices=("tcp", "udp"), default="tcp")
    parser.add_argument("--audio-chunk-ms", type=int, default=DEFAULT_AUDIO_CHUNK_MS)
    parser.add_argument("--model", choices=("cnn", "lstm"), help="Classification model to load for socket windows")
    parser.add_argument("--checkpoint", type=Path, help="Classification checkpoint used for live socket inference")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=1, help="PyTorch CPU thread count when a model is loaded")
    parser.add_argument(
        "--training-root",
        type=Path,
        default=PROJECT_ROOT / "runs" / "rtsp" / "web_sessions",
        help="Directory where socket audio/context sessions are persisted",
    )
    parser.add_argument(
        "--training-data-root",
        type=Path,
        default=PROJECT_ROOT / "runs" / "rtsp" / "training_data",
        help="Persistent raw/prepared dataset and training-job root for aiMode=1",
    )
    parser.add_argument("--training-split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--training-epochs", type=int, default=1)
    parser.add_argument("--training-device", choices=("auto", "cpu", "cuda"), default=None)
    parser.add_argument(
        "--training-with-context", action=argparse.BooleanOptionalAction, default=True,
        help="Automatic training: include the recorded CNC context (default enabled)",
    )
    parser.add_argument(
        "--training-predict-overrides", action=argparse.BooleanOptionalAction, default=False,
        help="Train spindle/feed heads only from observed valid override targets; default disabled",
    )
    parser.add_argument("--training-min-labeled-windows", type=int, default=DEFAULT_MINIMUM_LABELED_WINDOWS)
    parser.add_argument("--auto-train-on-stop", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--auto-promote", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--certificate",
        type=Path,
        default=DEFAULT_CERTIFICATE,
        help=f"PEM certificate file (default: {DEFAULT_CERTIFICATE})",
    )
    parser.add_argument(
        "--private-key",
        type=Path,
        default=DEFAULT_PRIVATE_KEY,
        help=f"PEM private key file (default: {DEFAULT_PRIVATE_KEY})",
    )
    return parser.parse_args(argv)


async def _run_server(args: argparse.Namespace) -> None:
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from Integration.socket_training_bridge import SocketTrainingBridge
    from Integration.socket_training_coordinator import TrainingCoordinator

    if (args.model is None) != (args.checkpoint is None):
        raise ValueError("--model and --checkpoint must be provided together")
    if args.threads < 1:
        raise ValueError("--threads must be positive")
    if args.training_epochs < 1 or args.training_min_labeled_windows < 1:
        raise ValueError("training epochs and minimum labelled windows must be positive")
    if args.auto_train_on_stop and args.model != "cnn":
        raise ValueError("automatic socket training is only available with --model cnn")
    if args.checkpoint is not None:
        args.checkpoint = args.checkpoint.expanduser().resolve()
        if not args.checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {args.checkpoint}")
        import torch
        torch.set_num_threads(args.threads)
    bridge = SocketTrainingBridge(
        args.training_root,
        print,
        transport=args.audio_transport,
        model=args.model,
        checkpoint=args.checkpoint,
        device=args.device,
        minimum_labeled_windows=args.training_min_labeled_windows,
        require_inference_model=True,
    )
    coordinator = TrainingCoordinator(
        data_root=args.training_data_root,
        split=args.training_split,
        epochs=args.training_epochs,
        device=args.training_device or args.device,
        threads=args.threads,
        with_context=args.training_with_context,
        predict_overrides=args.training_predict_overrides,
        min_labeled_windows=args.training_min_labeled_windows,
        auto_train=args.auto_train_on_stop,
        auto_promote=args.auto_promote,
        status_callback=bridge.update_training_status,
        checkpoint_callback=bridge.promote_checkpoint,
        logger=print,
    )
    bridge.training_coordinator = coordinator
    server = MachiningMonitorSocketServer(
        host=args.host,
        port=args.port,
        certificate_file=args.certificate,
        private_key_file=args.private_key,
        ffmpeg=args.ffmpeg,
        audio_transport=args.audio_transport,
        audio_chunk_ms=args.audio_chunk_ms,
        on_start=bridge.on_start,
        on_initial_context=bridge.on_initial_context,
        on_data=bridge.on_data,
        on_stop=bridge.on_stop,
        on_audio=bridge.on_audio_async,
        on_response=bridge.on_response,
        logger=print,
    )
    bridge.result_callback = server.publish_result_from_thread
    try:
        await server.serve_forever()
    finally:
        await server.stop()
        bridge.close(wait=True)
        coordinator.close(wait=False)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        asyncio.run(_run_server(args))
    except KeyboardInterrupt:
        print("MachiningMonitor Analyzer socket stopped.")
    except ValueError as exc:
        print(exc)
        print(
            "No se pudo iniciar el Analyzer: " + str(exc),
            file=sys.stderr,
        )
        return 2
    except (FileNotFoundError, OSError, ssl.SSLError) as exc:
        print(
            "No se pudo iniciar el servidor TLS: " + str(exc) +
            "\nGenere el certificado con: "
            ".\\Integration\\New-AnalyzerDevCertificate.ps1",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

