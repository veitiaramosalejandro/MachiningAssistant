"""Three-container runtime for the MachiningMonitor Analyzer.

The public TLS socket remains in the receiver process.  The receiver stores
every session in the shared ``runs`` volume and forwards only ``aiMode=2``
audio/context to the inference service.  The trainer consumes stopped
``aiMode=1`` sessions and publishes immutable model artifacts in the shared
``models`` volume.

The internal protocol is deliberately small and dependency-free: one JSON
object per line over the private Docker network.  PCM audio is base64 encoded
only on this internal hop; it never changes the public MachiningMonitor
protocol.
"""
from __future__ import annotations

import asyncio
import base64
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Awaitable, Callable
from uuid import UUID, uuid4

from Integration.machining_monitor_socket import MachiningMonitorSocketServer
from Integration.socket_training_bridge import SocketTrainingBridge
from Integration.socket_training_coordinator import (
    EXPECTED_RECORDED_CLASS_NAMES,
    TrainingCoordinator,
    _promotion_blockers,
)


MAX_INTERNAL_LINE_BYTES = 16 * 1024 * 1024
DEFAULT_RECEIVER_PORT = 7444
DEFAULT_TRAINER_PORT = 7551
DEFAULT_INFERENCE_PORT = 7552


def _env(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value if value is not None and value != "" else default


def _int_env(name: str, default: int) -> int:
    return int(_env(name, str(default)))


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_json(value: Any) -> Any:
    if isinstance(value, bytes):
        return base64.b64encode(value).decode("ascii")
    if isinstance(value, dict):
        return {str(key): _safe_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_json(item) for item in value]
    return value


async def _read_internal(reader: asyncio.StreamReader) -> dict[str, Any]:
    line = await reader.readline()
    if not line:
        raise EOFError("internal service connection closed")
    if len(line) > MAX_INTERNAL_LINE_BYTES:
        raise ValueError("internal service message is too large")
    value = json.loads(line.decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError("internal service message must be an object")
    return value


async def _write_internal(
    writer: asyncio.StreamWriter,
    payload: dict[str, Any],
    lock: asyncio.Lock | None = None,
) -> None:
    frame = (json.dumps(_safe_json(payload), ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    if lock is None:
        writer.write(frame)
        await writer.drain()
        return
    async with lock:
        writer.write(frame)
        await writer.drain()


def _session_id(value: Any) -> str:
    try:
        return str(UUID(str(value)))
    except (TypeError, ValueError, AttributeError) as exc:
        raise ValueError("sessionId must be a UUID") from exc


def _log(role: str, event: str, **details: Any) -> None:
    record = {"loggedAtUtc": _utc_now(), **details}
    suffix = " " + json.dumps(record, ensure_ascii=False, separators=(",", ":")) if details else ""
    print(f"[{role}] {event}{suffix}", flush=True)


def _trace_enabled() -> bool:
    return _env("ANALYSIS_TRACE", "false").strip().casefold() in {"1", "true", "yes", "on"}


def _trace_audio_every() -> int:
    return max(1, _int_env("ANALYSIS_LOG_AUDIO_EVERY", 25))


def _redact_trace_value(value: Any) -> Any:
    """Redact secrets before structured analysis traces reach Docker logs."""
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for key, item in value.items():
            normalized = str(key).casefold().replace("_", "")
            if any(marker in normalized for marker in ("password", "secret", "token", "apikey", "privatekey", "credential")):
                result[str(key)] = "[redacted]"
            else:
                result[str(key)] = _redact_trace_value(item)
        return result
    if isinstance(value, list):
        return [_redact_trace_value(item) for item in value]
    return value


def _trace(role: str, event: str, **details: Any) -> None:
    if _trace_enabled():
        _log(role, event, **_redact_trace_value(details))


def _internal_start_payload(payload: dict[str, Any]) -> dict[str, Any]:
    # The inference worker does not need the RTSP credentials.  The URL is
    # retained only for the existing session audit metadata, where it is
    # redacted by SocketTrainingBridge.
    return {
        key: payload[key]
        for key in ("sessionId", "url", "origin", "machineId", "executionId", "aiMode")
        if key in payload
    }


class InferenceClient:
    """One persistent receiver-to-inference connection per aiMode=2 session."""

    def __init__(
        self,
        host: str,
        port: int,
        result_callback: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        self.host = host
        self.port = port
        self.result_callback = result_callback
        self.reader: asyncio.StreamReader | None = None
        self.writer: asyncio.StreamWriter | None = None
        self.lock = asyncio.Lock()
        self.reader_task: asyncio.Task[None] | None = None
        self.stop_ack: asyncio.Future[None] | None = None
        self.audio_chunks_sent = 0
        self.audio_bytes_sent = 0

    async def start(self, payload: dict[str, Any]) -> None:
        try:
            self.reader, self.writer = await asyncio.open_connection(self.host, self.port)
            await _write_internal(self.writer, {"type": "start", "payload": _internal_start_payload(payload)})
            response = await _read_internal(self.reader)
            if response.get("type") == "error":
                raise RuntimeError(str(response.get("error", "inference start failed")))
            if response.get("type") != "accepted":
                raise RuntimeError("inference service returned an invalid start response")
            _trace(
                "RECEIVER",
                "ANALYSIS_REQUEST_SENT",
                messageType="start",
                sessionId=payload.get("sessionId"),
                aiMode=payload.get("aiMode"),
                inferenceHost=self.host,
                inferencePort=self.port,
                response=response.get("payload"),
            )
            self.reader_task = asyncio.create_task(self._read_results(), name=f"inference-results-{payload['sessionId']}")
        except Exception:
            if self.writer is not None:
                self.writer.close()
                try:
                    await self.writer.wait_closed()
                except OSError:
                    pass
            self.reader = None
            self.writer = None
            raise

    async def _send(self, message_type: str, payload: dict[str, Any]) -> None:
        if self.writer is None:
            raise RuntimeError("inference session is not connected")
        await _write_internal(self.writer, {"type": message_type, "payload": payload}, self.lock)

    async def send_data(self, payload: dict[str, Any]) -> None:
        _trace(
            "RECEIVER",
            "ANALYSIS_REQUEST_SENT",
            messageType="data",
            sessionId=payload.get("sessionId"),
            sequence=payload.get("sequence"),
            kind=payload.get("kind"),
            positionSeconds=payload.get("positionSeconds"),
            data=payload.get("data"),
        )
        await self._send("data", payload)

    async def send_initial_context(self, payload: dict[str, Any]) -> None:
        _trace(
            "RECEIVER",
            "ANALYSIS_REQUEST_SENT",
            messageType="initialContext",
            sessionId=payload.get("sessionId"),
            revisionId=payload.get("revisionId"),
            context=payload.get("context"),
        )
        await self._send("initialContext", payload)

    async def send_audio(self, chunk: dict[str, Any]) -> None:
        pcm = chunk.get("pcm16le")
        if not isinstance(pcm, (bytes, bytearray, memoryview)):
            raise ValueError("inference audio chunk has no pcm16le bytes")
        pcm_bytes = bytes(pcm)
        self.audio_chunks_sent += 1
        self.audio_bytes_sent += len(pcm_bytes)
        if self.audio_chunks_sent == 1 or self.audio_chunks_sent % _trace_audio_every() == 0:
            _trace(
                "RECEIVER",
                "ANALYSIS_AUDIO_SENT",
                sessionId=chunk.get("sessionId"),
                chunkNumber=self.audio_chunks_sent,
                firstFrame=chunk.get("firstFrame"),
                sampleRateHz=chunk.get("sampleRateHz", 44100),
                channels=chunk.get("channels", 2),
                pcmBytes=len(pcm_bytes),
                totalBytes=self.audio_bytes_sent,
                sha256=hashlib.sha256(pcm_bytes).hexdigest(),
            )
        payload = {key: value for key, value in chunk.items() if key != "pcm16le"}
        payload["pcm16leBase64"] = base64.b64encode(pcm_bytes).decode("ascii")
        await self._send("audio", payload)

    async def stop(self, session_id: str) -> None:
        if self.writer is not None:
            try:
                self.stop_ack = asyncio.get_running_loop().create_future()
                await self._send("stop", {"sessionId": session_id})
                try:
                    await asyncio.wait_for(self.stop_ack, timeout=10)
                except asyncio.TimeoutError:
                    _log("RECEIVER", "Inference stop acknowledgement timed out", sessionId=session_id)
            except (ConnectionError, OSError, RuntimeError):
                pass
            self.writer.close()
            try:
                await self.writer.wait_closed()
            except OSError:
                pass
        if self.reader_task is not None:
            self.reader_task.cancel()
            await asyncio.gather(self.reader_task, return_exceptions=True)
            self.reader_task = None
        self.reader = None
        self.writer = None
        self.stop_ack = None

    async def _read_results(self) -> None:
        assert self.reader is not None
        try:
            while True:
                message = await _read_internal(self.reader)
                if message.get("type") == "result" and isinstance(message.get("payload"), dict):
                    _trace(
                        "RECEIVER",
                        "ANALYSIS_RESPONSE_RECEIVED",
                        sessionId=message["payload"].get("sessionId"),
                        response=message["payload"],
                    )
                    await self.result_callback(message["payload"])
                elif message.get("type") == "accepted":
                    payload = message.get("payload")
                    if isinstance(payload, dict) and payload.get("state") == "stopped":
                        if self.stop_ack is not None and not self.stop_ack.done():
                            self.stop_ack.set_result(None)
                elif message.get("type") == "error":
                    _log("RECEIVER", "Inference service error", error=message.get("error"))
        except (EOFError, asyncio.CancelledError):
            return
        except (ConnectionError, OSError, ValueError, json.JSONDecodeError) as exc:
            _log("RECEIVER", "Inference result connection failed", error=type(exc).__name__)


class TrainingClient:
    def __init__(self, host: str, port: int) -> None:
        self.host = host
        self.port = port

    async def enqueue(self, session_id: str) -> dict[str, Any]:
        reader, writer = await asyncio.open_connection(self.host, self.port)
        try:
            await _write_internal(writer, {"type": "enqueue", "payload": {"sessionId": session_id, "aiMode": 1}})
            response = await _read_internal(reader)
            if response.get("type") == "error":
                raise RuntimeError(str(response.get("error", "training enqueue failed")))
            return response.get("payload") if isinstance(response.get("payload"), dict) else {"state": "trainingQueued"}
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass


class ReceiverService:
    def __init__(self) -> None:
        self.training_root = Path(_env("TRAINING_ROOT", "/app/runs/rtsp/web_sessions"))
        self.bridge = SocketTrainingBridge(
            self.training_root,
            lambda message: print(f"[RECEIVER] {message}", flush=True),
            transport=_env("AUDIO_TRANSPORT", "tcp"),
            require_inference_model=False,
            minimum_labeled_windows=_int_env("TRAINING_MIN_LABELED_WINDOWS", 120),
        )
        self.trainer = TrainingClient(_env("TRAINER_HOST", "machining-trainer"), _int_env("TRAINER_PORT", DEFAULT_TRAINER_PORT))
        self.inference_host = _env("INFERENCE_HOST", "machining-inference")
        self.inference_port = _int_env("INFERENCE_PORT", DEFAULT_INFERENCE_PORT)
        self.modes: dict[str, int] = {}
        self.inference_clients: dict[str, InferenceClient] = {}
        self.server: MachiningMonitorSocketServer | None = None

    async def on_start(self, payload: dict[str, Any]) -> str:
        session_id = _session_id(payload["sessionId"])
        mode = int(payload.get("aiMode", 1))
        client: InferenceClient | None = None
        if mode == 2:
            client = InferenceClient(self.inference_host, self.inference_port, self._publish_result)
            await client.start(payload)
        try:
            result = await asyncio.to_thread(self.bridge.on_start, payload)
        except Exception:
            if client is not None:
                await client.stop(session_id)
            raise
        self.modes[session_id] = mode
        if client is not None:
            self.inference_clients[session_id] = client
        return result

    async def on_initial_context(self, payload: dict[str, Any]) -> str:
        result = await asyncio.to_thread(self.bridge.on_initial_context, payload)
        client = self.inference_clients.get(str(payload["sessionId"]))
        if client is not None:
            await client.send_initial_context(payload)
        return result

    async def on_data(self, payload: dict[str, Any]) -> str:
        result = await asyncio.to_thread(self.bridge.on_data, payload)
        client = self.inference_clients.get(str(payload["sessionId"]))
        if client is not None:
            await client.send_data(payload)
        return result

    async def on_audio(self, chunk: dict[str, Any]) -> None:
        session_id = str(chunk["sessionId"])
        client = self.inference_clients.get(session_id)
        if client is not None:
            await client.send_audio(chunk)
        await self.bridge.on_audio_async(chunk)

    async def on_stop(self, payload: dict[str, Any]) -> dict[str, Any]:
        session_id = _session_id(payload["sessionId"])
        mode = self.modes.get(session_id, int(payload.get("aiMode", 1)))
        client = self.inference_clients.pop(session_id, None)
        if client is not None:
            await client.stop(session_id)
        result = await asyncio.to_thread(self.bridge.on_stop, payload)
        response = {"state": result} if isinstance(result, str) else dict(result)
        if mode == 1:
            try:
                training = await self.trainer.enqueue(session_id)
                response.update({
                    "trainingState": training.get("trainingState", "queued"),
                    "training": training,
                })
            except (ConnectionError, OSError, RuntimeError) as exc:
                _log("RECEIVER", "Training service enqueue failed", sessionId=session_id, error=type(exc).__name__)
                response.update({"trainingState": "failed", "trainingMessage": "training service unavailable"})
        self.modes.pop(session_id, None)
        return response

    async def on_unknown_stop(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Recover a persisted session whose in-memory socket state was lost."""
        session_id = _session_id(payload["sessionId"])
        metadata_path = self.training_root / session_id / "session.metadata.json"
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("persisted session metadata is unavailable") from exc
        if not isinstance(metadata, dict) or metadata.get("session_id") != session_id:
            raise ValueError("persisted session metadata has an invalid identity")
        if metadata.get("status") in {"stopped", "completed"}:
            return {"sessionId": session_id, "state": "alreadyStopped"}
        recovery_payload = {
            "sessionId": session_id,
            "url": metadata.get("rtsp_url"),
            "origin": metadata.get("origin", "Driver"),
            "machineId": metadata.get("machine_id"),
            "executionId": metadata.get("execution_id"),
            "aiMode": int(metadata.get("ai_mode", 1)),
        }
        await asyncio.to_thread(self.bridge.on_start, recovery_payload)
        result = await self.on_stop({**payload, "aiMode": recovery_payload["aiMode"]})
        response = {"state": result} if isinstance(result, str) else dict(result)
        response["state"] = "stoppedRecovered"
        response["recovered"] = True
        return response

    async def _publish_result(self, payload: dict[str, Any]) -> None:
        _trace(
            "RECEIVER",
            "ANALYSIS_RESPONSE_PUBLISHED",
            sessionId=payload.get("sessionId"),
            response=payload,
        )
        if self.server is not None:
            self.server.publish_result_from_thread(payload)

    async def serve(self) -> None:
        server = MachiningMonitorSocketServer(
            host=_env("ANALYZER_HOST", "0.0.0.0"),
            port=_int_env("ANALYZER_CONTAINER_PORT", DEFAULT_RECEIVER_PORT),
            certificate_file=_env("ANALYZER_CERTIFICATE", "/app/certs/machining-assistant-analyzer.crt"),
            private_key_file=_env("ANALYZER_PRIVATE_KEY", "/app/certs/machining-assistant-analyzer.key"),
            ffmpeg=_env("FFMPEG_BINARY", "ffmpeg"),
            audio_transport=_env("AUDIO_TRANSPORT", "tcp"),
            audio_chunk_ms=_int_env("AUDIO_CHUNK_MS", 20),
            on_start=self.on_start,
            on_initial_context=self.on_initial_context,
            on_data=self.on_data,
            on_stop=self.on_stop,
            on_unknown_stop=self.on_unknown_stop,
            on_audio=self.on_audio,
            on_response=self.bridge.on_response,
            logger=lambda message: print(f"[RECEIVER] {message}", flush=True),
        )
        self.server = server
        await server.serve_forever()


class ModelArtifactStore:
    def __init__(self, root: Path) -> None:
        self.root = root.expanduser().resolve()
        self.versions = self.root / "versions"
        self.current = self.root / "current.json"

    def publish(self, checkpoint: Path) -> Path:
        checkpoint = Path(checkpoint).expanduser().resolve()
        metrics_path = checkpoint.with_name("metrics.json")
        blockers = _promotion_blockers(metrics_path)
        if blockers:
            raise ValueError(
                "Refusing to publish an incompatible checkpoint: " + "; ".join(blockers)
            )
        version = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
        target_dir = self.versions / version
        target_dir.mkdir(parents=True, exist_ok=False)
        target = target_dir / "best.pt"
        shutil.copy2(checkpoint, target)
        if metrics_path.is_file():
            shutil.copy2(metrics_path, target_dir / "metrics.json")
        manifest = {
            "model": "cnn",
            "version": version,
            "checkpoint": str(target.relative_to(self.root)).replace("\\", "/"),
            "sourceCheckpoint": str(checkpoint),
            "publishedAtUtc": _utc_now(),
            "class_names": list(EXPECTED_RECORDED_CLASS_NAMES),
            "num_classes": len(EXPECTED_RECORDED_CLASS_NAMES),
        }
        temporary = self.current.with_name(f".{self.current.name}.{uuid4().hex}.tmp")
        try:
            temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            os.replace(temporary, self.current)
        finally:
            temporary.unlink(missing_ok=True)
        _log("TRAINER", "MODEL_READY", version=version, checkpoint=str(target))
        return target

    @staticmethod
    def latest_non_synthetic_checkpoint(root: Path) -> Path | None:
        candidates: list[tuple[float, Path]] = []
        root = Path(root).expanduser().resolve()
        if not root.is_dir():
            return None
        for metrics_path in root.rglob("metrics.json"):
            checkpoint = metrics_path.with_name("best.pt")
            if not checkpoint.is_file():
                continue
            try:
                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                if (
                    metrics.get("task") != "classification"
                    or metrics.get("synthetic_only") is not False
                    or metrics.get("class_names") != list(EXPECTED_RECORDED_CLASS_NAMES)
                    or _promotion_blockers(metrics_path)
                ):
                    continue
                candidates.append((metrics_path.stat().st_mtime, checkpoint))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                continue
        return max(candidates, key=lambda item: item[0])[1] if candidates else None


class TrainingService:
    def __init__(self) -> None:
        self.training_root = Path(_env("TRAINING_ROOT", "/app/runs/rtsp/web_sessions")).expanduser().resolve()
        self.data_root = Path(_env("TRAINING_DATA_ROOT", "/app/runs/rtsp/training_data")).expanduser().resolve()
        self.artifacts = ModelArtifactStore(Path(_env("MODEL_ARTIFACT_ROOT", "/app/models")))
        if not self.artifacts.current.is_file():
            bootstrap = self.artifacts.latest_non_synthetic_checkpoint(self.data_root)
            if bootstrap is not None:
                self.artifacts.publish(bootstrap)
        self.coordinator = TrainingCoordinator(
            data_root=self.data_root,
            split=_env("TRAINING_SPLIT", "train"),
            epochs=_int_env("TRAINING_EPOCHS", 1),
            device=_env("TRAINING_DEVICE", "cpu"),
            threads=_int_env("PYTORCH_THREADS", 1),
            with_context=True,
            predict_overrides=_env("TRAINING_PREDICT_OVERRIDES", "false").casefold() == "true",
            min_labeled_windows=_int_env("TRAINING_MIN_LABELED_WINDOWS", 120),
            auto_train=_env("AUTO_TRAIN_ON_STOP", "true").casefold() != "false",
            auto_promote=True,
            status_callback=self._status,
            checkpoint_callback=self.artifacts.publish,
            logger=lambda message: print(f"[TRAINER] {message}", flush=True),
        )
        self._recover_pending_training()

    def _recover_pending_training(self) -> None:
        """Requeue persisted jobs after a trainer restart.

        TrainingCoordinator deliberately keeps only the executor state in
        memory.  The receiver persists the last state in each session, so a
        container restart must rebuild the queue instead of leaving sessions
        permanently stuck in ``queued``/``preparing``.
        """
        pending_states = {"queued", "exporting", "preparing", "training"}
        for status_path in sorted(self.training_root.glob("*/training.status.json")):
            try:
                status = json.loads(status_path.read_text(encoding="utf-8"))
                session_id = _session_id(status.get("sessionId"))
                state = status.get("training_state")
                if state not in pending_states:
                    continue
                metadata_path = status_path.parent / "session.metadata.json"
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                if int(metadata.get("ai_mode", 0)) != 1:
                    continue
                result = self.coordinator.enqueue(session_id, status_path.parent, 1)
                _log("TRAINER", "TRAINING_RECOVERED", sessionId=session_id, previousState=state, state=result.get("trainingState"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
                _log("TRAINER", "TRAINING_RECOVERY_SKIPPED", path=str(status_path), error=type(exc).__name__)

    def _status(self, session_id: str, values: dict[str, Any]) -> None:
        session_dir = self.training_root / session_id
        session_dir.mkdir(parents=True, exist_ok=True)
        status = {"sessionId": session_id, "updatedAtUtc": _utc_now(), **values}
        target = session_dir / "training.status.json"
        temporary = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
        try:
            temporary.write_text(json.dumps(_safe_json(status), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        _log("TRAINER", "TRAINING", sessionId=session_id, state=values.get("training_state"), message=values.get("training_message"))

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            message = await _read_internal(reader)
            if message.get("type") != "enqueue" or not isinstance(message.get("payload"), dict):
                raise ValueError("unsupported trainer command")
            payload = message["payload"]
            session_id = _session_id(payload.get("sessionId"))
            if int(payload.get("aiMode", 0)) != 1:
                raise ValueError("trainer accepts only aiMode=1")
            response = self.coordinator.enqueue(session_id, self.training_root / session_id, 1)
            await _write_internal(writer, {"type": "accepted", "payload": response})
        except (EOFError, ConnectionError, OSError):
            pass
        except Exception as exc:
            _log("TRAINER", "Training request rejected", error=type(exc).__name__)
            try:
                await _write_internal(writer, {"type": "error", "error": str(exc)})
            except (ConnectionError, OSError):
                pass
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass

    async def serve(self) -> None:
        server = await asyncio.start_server(
            self._handle,
            "0.0.0.0",
            _int_env("TRAINER_PORT", DEFAULT_TRAINER_PORT),
            limit=MAX_INTERNAL_LINE_BYTES,
        )
        _log("TRAINER", "Training service listening", port=_int_env("TRAINER_PORT", DEFAULT_TRAINER_PORT))
        async with server:
            await server.serve_forever()


class InferenceService:
    def __init__(self) -> None:
        self.manifest = Path(_env("MODEL_MANIFEST", "/app/models/current.json")).expanduser().resolve()
        self.artifact_root = self.manifest.parent
        checkpoint_value = _env("INFERENCE_CHECKPOINT", "")
        configured_checkpoint = Path(checkpoint_value).expanduser().resolve() if checkpoint_value else None
        # The manifest is the source of truth. Explicit checkpoints are only
        # bootstrap fallbacks for a deployment that has not published its
        # first model yet; they must never win over the active model version.
        checkpoint = self._manifest_checkpoint()
        if checkpoint is None and configured_checkpoint is not None:
            if self._checkpoint_is_non_synthetic(configured_checkpoint):
                checkpoint = configured_checkpoint
            else:
                _log("INFERENCE", "Configured checkpoint ignored", checkpoint=str(configured_checkpoint), reason="missing_or_incompatible")
        if checkpoint is None:
            checkpoint = self._configured_checkpoint()
        if checkpoint is None:
            checkpoint = self._latest_non_synthetic_checkpoint()
        if checkpoint is not None and not checkpoint.is_file():
            raise FileNotFoundError(f"Inference checkpoint not found: {checkpoint}")
        self.loop: asyncio.AbstractEventLoop | None = None
        self.writers: dict[str, asyncio.StreamWriter] = {}
        self.writer_locks: dict[int, asyncio.Lock] = {}
        model_name = _env("MODEL_NAME", "cnn")
        self.bridge = SocketTrainingBridge(
            Path(_env("INFERENCE_SESSION_ROOT", "/app/runs/rtsp/inference_sessions")),
            lambda message: print(f"[INFERENCE] {message}", flush=True),
            model=model_name if checkpoint is not None else None,
            checkpoint=checkpoint,
            device=_env("MACHINING_DEVICE", "cpu"),
            require_inference_model=True,
        )
        if checkpoint is None:
            self.bridge.model_id = model_name
        self.bridge.result_callback = self._publish_result
        self.loaded_checkpoint = str(checkpoint) if checkpoint else ""

    @staticmethod
    def _checkpoint_is_non_synthetic(checkpoint: Path) -> bool:
        metrics_path = checkpoint.with_name("metrics.json")
        metrics = None
        if metrics_path.is_file():
            try:
                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                return False
        else:
            # Published versions historically contained only best.pt.  New
            # checkpoints also carry the immutable metrics object, so validate
            # those artifacts without requiring a sidecar file.
            try:
                import torch
                state = torch.load(checkpoint, map_location="cpu", weights_only=True)
                metrics = state.get("metrics") if isinstance(state, dict) else None
            except (OSError, RuntimeError, TypeError, ValueError, ImportError):
                return False
        if not isinstance(metrics, dict):
            return False
        blocker_source = metrics_path if metrics_path.is_file() else metrics
        return (
            metrics.get("task") == "classification"
            and metrics.get("synthetic_only") is False
            and metrics.get("class_names") == list(EXPECTED_RECORDED_CLASS_NAMES)
            and not _promotion_blockers(blocker_source)
        )

    def _configured_checkpoint(self) -> Path | None:
        configured = _env("MACHINING_CHECKPOINT", "")
        if not configured:
            return None
        candidate = Path(configured).expanduser()
        if not candidate.is_absolute():
            candidate = Path("/app") / candidate
        candidate = candidate.resolve()
        if candidate.is_file() and self._checkpoint_is_non_synthetic(candidate):
            return candidate
        _log("INFERENCE", "Configured checkpoint ignored", checkpoint=str(candidate), reason="missing_or_incompatible")
        return None

    def _latest_non_synthetic_checkpoint(self) -> Path | None:
        root = Path(_env("INFERENCE_BOOTSTRAP_ROOT", "/app/runs/rtsp/training_data")).expanduser().resolve()
        candidates: list[tuple[float, Path]] = []
        if root.is_dir():
            for metrics_path in root.rglob("metrics.json"):
                checkpoint = metrics_path.with_name("best.pt")
                if checkpoint.is_file() and self._checkpoint_is_non_synthetic(checkpoint):
                    try:
                        candidates.append((metrics_path.stat().st_mtime, checkpoint))
                    except OSError:
                        continue
        if not candidates:
            return None
        checkpoint = max(candidates, key=lambda item: item[0])[1]
        _log("INFERENCE", "MODEL_BOOTSTRAP", checkpoint=str(checkpoint), source="latest_non_synthetic_checkpoint")
        return checkpoint

    def _publish_result(self, payload: dict[str, Any]) -> None:
        _trace(
            "INFERENCE",
            "ANALYSIS_RESPONSE_SENT",
            sessionId=payload.get("sessionId"),
            response=payload,
        )
        if self.loop is None:
            return
        session_id = payload.get("sessionId")
        if not isinstance(session_id, str):
            return
        writer = self.writers.get(session_id)
        if writer is None:
            return
        lock = self.writer_locks.setdefault(id(writer), asyncio.Lock())
        future = asyncio.run_coroutine_threadsafe(
            _write_internal(writer, {"type": "result", "payload": payload}, lock), self.loop
        )
        future.add_done_callback(lambda completed: completed.exception() if not completed.cancelled() else None)

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        session_id: str | None = None
        session_stopped = False
        audio_chunks_received = 0
        audio_bytes_received = 0
        lock = self.writer_locks.setdefault(id(writer), asyncio.Lock())
        try:
            while True:
                message = await _read_internal(reader)
                message_type = message.get("type")
                payload = message.get("payload")
                if not isinstance(payload, dict):
                    raise ValueError("inference payload must be an object")
                if message_type == "start":
                    session_id = _session_id(payload.get("sessionId"))
                    _trace(
                        "INFERENCE",
                        "ANALYSIS_REQUEST_RECEIVED",
                        messageType="start",
                        sessionId=session_id,
                        payload=payload,
                    )
                    await asyncio.to_thread(self.bridge.on_start, payload)
                    self.writers[session_id] = writer
                    await _write_internal(writer, {"type": "accepted", "payload": {"sessionId": session_id, "state": "accepted"}}, lock)
                elif message_type == "initialContext":
                    _trace(
                        "INFERENCE",
                        "ANALYSIS_REQUEST_RECEIVED",
                        messageType="initialContext",
                        sessionId=payload.get("sessionId"),
                        payload=payload,
                    )
                    await asyncio.to_thread(self.bridge.on_initial_context, payload)
                elif message_type == "data":
                    _trace(
                        "INFERENCE",
                        "ANALYSIS_REQUEST_RECEIVED",
                        messageType="data",
                        sessionId=payload.get("sessionId"),
                        sequence=payload.get("sequence"),
                        kind=payload.get("kind"),
                        positionSeconds=payload.get("positionSeconds"),
                        data=payload.get("data"),
                    )
                    await asyncio.to_thread(self.bridge.on_data, payload)
                elif message_type == "audio":
                    encoded = payload.pop("pcm16leBase64", None)
                    if not isinstance(encoded, str):
                        raise ValueError("inference audio has no pcm16leBase64")
                    pcm_bytes = base64.b64decode(encoded, validate=True)
                    audio_chunks_received += 1
                    audio_bytes_received += len(pcm_bytes)
                    if audio_chunks_received == 1 or audio_chunks_received % _trace_audio_every() == 0:
                        _trace(
                            "INFERENCE",
                            "ANALYSIS_AUDIO_RECEIVED",
                            sessionId=payload.get("sessionId"),
                            chunkNumber=audio_chunks_received,
                            firstFrame=payload.get("firstFrame"),
                            sampleRateHz=payload.get("sampleRateHz", 44100),
                            channels=payload.get("channels", 2),
                            pcmBytes=len(pcm_bytes),
                            totalBytes=audio_bytes_received,
                            sha256=hashlib.sha256(pcm_bytes).hexdigest(),
                        )
                    payload["pcm16le"] = pcm_bytes
                    await self.bridge.on_audio_async(payload)
                elif message_type == "stop":
                    _trace(
                        "INFERENCE",
                        "ANALYSIS_REQUEST_RECEIVED",
                        messageType="stop",
                        sessionId=payload.get("sessionId"),
                    )
                    if session_id is not None:
                        await asyncio.to_thread(self.bridge.wait_for_response_idle, session_id)
                        await asyncio.to_thread(self.bridge.on_stop, payload)
                        session_stopped = True
                    await _write_internal(writer, {"type": "accepted", "payload": {"sessionId": session_id, "state": "stopped"}}, lock)
                    break
                else:
                    raise ValueError("unsupported inference command")
        except (EOFError, ConnectionError, OSError):
            pass
        except Exception as exc:
            _log("INFERENCE", "Inference request failed", sessionId=session_id, error=type(exc).__name__, detail=str(exc))
            try:
                await _write_internal(writer, {"type": "error", "error": str(exc)}, lock)
            except (ConnectionError, OSError):
                pass
        finally:
            if session_id is not None and not session_stopped:
                try:
                    await asyncio.to_thread(self.bridge.on_stop, {"sessionId": session_id})
                except (OSError, ValueError, RuntimeError):
                    pass
            if session_id is not None:
                self.writers.pop(session_id, None)
            self.writer_locks.pop(id(writer), None)
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass

    def _manifest_checkpoint(self) -> Path | None:
        if not self.manifest.is_file():
            return None
        try:
            payload = json.loads(self.manifest.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                return None
            if payload.get("class_names") != list(EXPECTED_RECORDED_CLASS_NAMES):
                return None
            relative = payload.get("checkpoint")
            if not isinstance(relative, str):
                return None
            path = (self.artifact_root / relative).resolve()
            if self.artifact_root not in path.parents or not path.is_file():
                return None
            return path if self._checkpoint_is_non_synthetic(path) else None
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return None

    async def _watch_models(self) -> None:
        while True:
            checkpoint = self._manifest_checkpoint()
            if checkpoint is not None and str(checkpoint) != self.loaded_checkpoint:
                try:
                    await asyncio.to_thread(self.bridge.promote_checkpoint, checkpoint)
                    self.loaded_checkpoint = str(checkpoint)
                    _log("INFERENCE", "MODEL_LOADED", checkpoint=str(checkpoint))
                except (OSError, ValueError, RuntimeError) as exc:
                    _log("INFERENCE", "Model promotion failed", error=type(exc).__name__)
            await asyncio.sleep(2)

    async def serve(self) -> None:
        self.loop = asyncio.get_running_loop()
        server = await asyncio.start_server(
            self._handle,
            "0.0.0.0",
            _int_env("INFERENCE_PORT", DEFAULT_INFERENCE_PORT),
            limit=MAX_INTERNAL_LINE_BYTES,
        )
        _log("INFERENCE", "Inference service listening", port=_int_env("INFERENCE_PORT", DEFAULT_INFERENCE_PORT), modelLoaded=bool(self.loaded_checkpoint))
        watcher = asyncio.create_task(self._watch_models(), name="model-watcher")
        try:
            async with server:
                await server.serve_forever()
        finally:
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)
            self.bridge.close(wait=True)


def _run(role: str) -> None:
    if role == "receiver":
        asyncio.run(ReceiverService().serve())
    elif role == "trainer":
        asyncio.run(TrainingService().serve())
    elif role == "inference":
        asyncio.run(InferenceService().serve())
    else:
        raise SystemExit(f"unknown Docker service role: {role}")


if __name__ == "__main__":
    import sys

    _run(sys.argv[1] if len(sys.argv) > 1 else _env("SERVICE_ROLE", "receiver"))
