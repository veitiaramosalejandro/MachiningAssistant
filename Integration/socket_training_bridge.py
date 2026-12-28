"""Persist socket audio and CNC context as aligned RTSP training windows.

The socket transports context JSON and the Analyzer-side RTSP worker transports
PCM audio. This bridge joins both streams by ``sessionId`` and audio frame
position. It deliberately keeps raw context separate from the model context
contract and only emits a training context when all seven ``rtsp_stream``
features are present and numeric.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import threading
import tempfile
import time
import wave
from typing import Any, Callable

import numpy as np

from Dataset.Preprocessing.quality_context import ContextTimeline
from Dataset.Preprocessing.fourclass_data import (
    RECORDED_MODEL_CLASS_NAMES,
    RECORDED_QUALITY_CLASS_NAMES,
)
from classification_streaming import StreamingClassifier
from Integration.rtsp_cnc_metadata import STREAM_FEATURE_NAMES, build_stream_feature_vector
from Integration.socket_inference_coordinator import InferenceCoordinator


SAMPLE_RATE_HZ = 44100
CHANNELS = 2
SAMPLE_BYTES = 2
WINDOW_FRAMES = SAMPLE_RATE_HZ * 5
WINDOW_BYTES = WINDOW_FRAMES * CHANNELS * SAMPLE_BYTES
MIN_TRAINING_SECONDS = 600
MINIMUM_LABELED_WINDOWS = MIN_TRAINING_SECONDS // 5
# The live inference contract is seven quality scores (1..7). Score 0 is an
# annotation value meaning "Unclassified" and must never be a model output.
MODEL_CLASS_NAMES = tuple(RECORDED_MODEL_CLASS_NAMES)

# Ground-truth labels received in the CNC context for an ``aiMode=1``
# learning session.  The score is the operator/API value; ``label_index`` is
# the zero-based target expected by RawFourClassDataset.
QUALITY_CLASSIFICATION_TO_SCORE = {
    "UNCLASSIFIED": 0,
    "NON-COMPLIANT": 1,
    "NONCONFORMING": 1,
    "NON-CONFORMING": 1,
    "POOR": 2,
    "DEFICIENT": 2,
    "COMPLIANT": 3,
    "CONFORMING": 3,
    "GOOD": 4,
    "EXCELLENT": 5,
    "OFF": 6,
    "EMPTY": 7,
}
QUALITY_SCORE_TO_DATASET_LABEL = {
    0: "Unclassified",
    1: "Non-conforming",
    2: "Deficient",
    3: "Conforming",
    4: "Good",
    5: "Excellent",
    6: "Off",
    7: "Empty",
}


def _normalize_quality_classification(value: Any) -> tuple[str, int, int]:
    """Return canonical label, operator score, and dataset label index.

    The value is the operator's 0..7 enum, not a model prediction.  Numeric
    scores remain numeric in the persisted annotation so the audit trail cannot
    confuse an observed target with a display name.
    """
    if isinstance(value, bool):
        raise ValueError("qualityClassification must be one of the defined labels or scores 0..7")
    if isinstance(value, int):
        score = value
        if score not in QUALITY_SCORE_TO_DATASET_LABEL:
            raise ValueError("qualityClassification score must be an integer between 0 and 7")
        label = {
            0: "UNCLASSIFIED", 1: "NON-COMPLIANT", 2: "DEFICIENT", 3: "COMPLIANT",
            4: "GOOD", 5: "EXCELLENT", 6: "OFF", 7: "EMPTY",
        }[score]
    elif isinstance(value, str):
        label = value.strip().upper().replace("_", "-").replace("NON-CONFORMING", "NON-COMPLIANT")
        if label not in QUALITY_CLASSIFICATION_TO_SCORE:
            raise ValueError(
                "qualityClassification must be one of the Analyzer labels or an integer score 0..7"
            )
        score = QUALITY_CLASSIFICATION_TO_SCORE[label]
        label = {
            0: "UNCLASSIFIED", 1: "NON-COMPLIANT", 2: "DEFICIENT", 3: "COMPLIANT",
            4: "GOOD", 5: "EXCELLENT", 6: "OFF", 7: "EMPTY",
        }[score]
    else:
        raise ValueError("qualityClassification must be a label or integer score in 0..7")
    # Keep the historical 1..5 dataset index for existing exports.  The newly
    # explicit enum values 0, 6 and 7 retain their numeric index because they
    # do not have a legacy five-grade offset.
    label_index = score - 1 if 1 <= score <= 5 else score
    return label, score, label_index


def _quality_from_context(raw_context: object) -> tuple[str, int, int] | None:
    if not isinstance(raw_context, dict):
        return None
    candidates = [raw_context]
    for key in ("context", "Context"):
        nested = raw_context.get(key)
        if isinstance(nested, dict):
            candidates.append(nested)
    for candidate in candidates:
        for key in ("qualityClassification", "QualityClassification"):
            if key in candidate:
                return _normalize_quality_classification(candidate[key])
    return None


def _checkpoint_contract() -> dict[str, Any]:
    return {
        "model_family": "CNN1D-VAE",
        "task": "classification",
        "context_contract": "rtsp_stream",
        "context_dim": len(STREAM_FEATURE_NAMES),
        "context_features": list(STREAM_FEATURE_NAMES),
        "class_names": list(MODEL_CLASS_NAMES),
        "quality_class_map": {
            str(index): RECORDED_QUALITY_CLASS_NAMES[index]
            for index in range(1, len(RECORDED_QUALITY_CLASS_NAMES))
        },
        "output_fields": [
            "qualityClassification",
            "spindleOverridePercent",
            "feedOverridePercent",
        ],
    }


def _json_line(path: Path, value: object) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def _redact_log_value(value: Any) -> Any:
    """Redact credentials before emitting operational Docker logs."""
    if isinstance(value, dict):
        safe: dict[str, Any] = {}
        for key, item in value.items():
            normalized = str(key).casefold().replace("_", "")
            if any(marker in normalized for marker in (
                "password", "secret", "token", "apikey", "privatekey", "credential",
            )):
                safe[str(key)] = "[redacted]"
            else:
                safe[str(key)] = _redact_log_value(item)
        return safe
    if isinstance(value, list):
        return [_redact_log_value(item) for item in value]
    if isinstance(value, tuple):
        return [_redact_log_value(item) for item in value]
    return value


def _docker_log(logger: Callable[[str], None], group: str, event: dict[str, Any]) -> None:
    record = {
        "loggedAtUtc": datetime.now(timezone.utc).isoformat(),
        **event,
    }
    logger(f"[{group}] {json.dumps(_redact_log_value(record), ensure_ascii=False, allow_nan=False)}")


def _stream_context_from_socket_context(raw: object, *, session_id: str, sequence: int) -> dict[str, Any]:
    """Adapt the explicit MachiningContext fields to the RTSP feature schema.

    No values are inferred. Missing fields remain missing and are rejected by
    ``build_stream_feature_vector`` below.
    """
    if not isinstance(raw, dict):
        raise ValueError("socket Context must be an object")

    def field(name: str) -> Any:
        return raw.get(name, raw.get(name[:1].lower() + name[1:]))

    # MachiningMonitor's current analysis.data payload is a direct
    # MachiningContext (camelCase, with parameters/tool at the root). Keep it
    # inside the independent stream contract instead of flattening it.
    has_context_identity = any(
        name in raw
        for name in ("schemaVersion", "contextId", "machineId", "driverSessionId", "occurredAtUtc")
    )
    if has_context_identity and (
        isinstance(raw.get("parameters"), dict)
        or isinstance(raw.get("Parameters"), dict)
        or isinstance(raw.get("tool"), dict)
        or isinstance(raw.get("Tool"), dict)
    ):
        def member(value: object, name: str) -> Any:
            if not isinstance(value, dict):
                return None
            return value.get(name, value.get(name[:1].lower() + name[1:]))

        def observed(value: object, name: str, flat_name: str) -> Any:
            nested = member(value, name)
            return nested if nested is not None else field(flat_name)

        source_tool = raw.get("Tool", raw.get("tool"))
        source_parameters = raw.get("Parameters", raw.get("parameters"))
        source_spindle = member(source_parameters, "SpindleSpeed")
        source_feed = member(source_parameters, "FeedRate")
        normalized = dict(raw)
        normalized["Tool"] = {
            "DiameterMm": observed(source_tool, "DiameterMm", "ToolDiameterMm"),
        }
        normalized["Parameters"] = {
            "SpindleSpeed": {
                "ProgrammedRpm": observed(source_spindle, "ProgrammedRpm", "ProgrammedSpindleRpm"),
                "AdjustmentPercent": observed(source_spindle, "AdjustmentPercent", "SpindleOverridePercent"),
                "AdjustedRpm": observed(source_spindle, "AdjustedRpm", "AdjustedSpindleRpm"),
            },
            "FeedRate": {
                "ProgrammedMmPerMin": observed(source_feed, "ProgrammedMmPerMin", "ProgrammedFeedMmPerMin"),
                "AdjustmentPercent": observed(source_feed, "AdjustmentPercent", "FeedOverridePercent"),
                "AdjustedMmPerMin": observed(source_feed, "AdjustedMmPerMin", "AdjustedFeedMmPerMin"),
            },
        }
        return {
            "type": "context",
            "recordingId": field("ExecutionId") or session_id,
            "sequence": sequence,
            "context": {"context": normalized},
        }

    # A sender may already provide the independent stream contract.
    if isinstance(raw.get("context"), dict) or isinstance(raw.get("parameters"), dict):
        candidate = dict(raw)
        candidate.setdefault("type", "context")
        candidate.setdefault("recordingId", field("ExecutionId") or session_id)
        candidate.setdefault("sequence", sequence)
        return candidate

    # MachiningMonitor sends the observed MachiningContext with PascalCase
    # members. Preserve that context inside the stream contract instead of
    # flattening or inventing fields. build_stream_feature_vector then reads:
    # context.context.Parameters and context.context.Tool.
    if isinstance(raw.get("Parameters"), dict) or isinstance(raw.get("Tool"), dict):
        return {
            "type": "context",
            "recordingId": field("ExecutionId") or session_id,
            "sequence": sequence,
            "context": {"context": dict(raw)},
        }

    candidate = {
        "type": "context",
        "recordingId": field("ExecutionId") or session_id,
        "sequence": sequence,
        "timestampSeconds": field("OccurredAtSeconds"),
        "context": {
            "context": {
                "Tool": {"DiameterMm": field("ToolDiameterMm")},
                "Parameters": {
                    "SpindleSpeed": {
                        "ProgrammedRpm": field("ProgrammedSpindleRpm"),
                        "AdjustmentPercent": field("SpindleOverridePercent"),
                        "AdjustedRpm": field("AdjustedSpindleRpm"),
                    },
                    "FeedRate": {
                        "ProgrammedMmPerMin": field("ProgrammedFeedMmPerMin"),
                        "AdjustmentPercent": field("FeedOverridePercent"),
                        "AdjustedMmPerMin": field("AdjustedFeedMmPerMin"),
                    },
                },
            }
        },
    }
    return candidate


def _model_context_from_socket_context(raw: object) -> dict[str, Any]:
    """Normalize the complete ``kind=context`` payload for the CNN encoder.

    MachiningMonitor sends a flat camelCase ``data`` object.  The dataset and
    context encoder use the canonical ``Tool``/``Parameters`` shape, so use the
    same adapter as the stopped-session exporter.  The adapter preserves only
    observed values and removes ``qualityClassification`` from model features:
    it is the supervised target in ``aiMode=1``, not an input feature.
    """
    if not isinstance(raw, dict):
        raise ValueError("socket Context must be an object")
    # Keep one normalization implementation for live inference and the
    # post-stop training exporter.  The import is local because the exporter
    # imports this bridge for the quality-label helper.
    from Integration.socket_training_coordinator import _canonical_context

    return _canonical_context(raw)


class SocketTrainingBridge:
    """One persisted capture/training session per Analyzer socket session."""

    def __init__(
        self,
        root: Path,
        logger,
        *,
        transport: str = "tcp",
        model: str | None = None,
        checkpoint: Path | None = None,
        device: str = "auto",
        predictor: Any | None = None,
        result_callback: Callable[[dict[str, Any]], None] | None = None,
        training_coordinator: Any | None = None,
        inference_coordinator: InferenceCoordinator | None = None,
        minimum_labeled_windows: int = MINIMUM_LABELED_WINDOWS,
        require_inference_model: bool = False,
    ) -> None:
        if predictor is not None and (model is not None or checkpoint is not None):
            raise ValueError("Use predictor or model/checkpoint, not both")
        if (model is None) != (checkpoint is None):
            raise ValueError("model and checkpoint must be provided together")
        self.root = root.expanduser().resolve()
        self.logger = logger
        self.transport = transport
        # A receiver may start before the first model has been trained.  Keep
        # the selected model family so a later artifact can be promoted by the
        # inference service without requiring a process restart.
        self.model_id = model or ("cnn" if require_inference_model else None)
        self.checkpoint = checkpoint.expanduser().resolve() if checkpoint is not None else None
        self.device = device
        self.result_callback = result_callback
        self.training_coordinator = training_coordinator
        self.inference_coordinator = inference_coordinator or InferenceCoordinator(
            self._process_inference_chunk,
            logger=logger,
        )
        if minimum_labeled_windows < 1:
            raise ValueError("minimum_labeled_windows must be positive")
        self.minimum_labeled_windows = minimum_labeled_windows
        self.require_inference_model = bool(require_inference_model)
        if self.checkpoint is not None and not self.checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {self.checkpoint}")
        if predictor is not None:
            self.predictor = predictor
        elif model is not None and self.checkpoint is not None:
            from model_registry import load_runtime

            # The bridge creates the real session-bound provider when the
            # stream starts.  A placeholder is needed only while the registry
            # validates/loads a context-aware checkpoint.
            runtime = load_runtime(
                model,
                self.checkpoint,
                "classification",
                device=device,
                context_provider=lambda _start, _end: {},
            )
            self.predictor = runtime.engine
            self._validate_model_class_contract(self.predictor, "loaded checkpoint")
        else:
            self.predictor = None
        if self.predictor is not None:
            if getattr(self.predictor, "sample_rate", SAMPLE_RATE_HZ) != SAMPLE_RATE_HZ:
                raise ValueError("Socket model must consume 44100 Hz audio")
            if getattr(self.predictor, "valid_frames", WINDOW_FRAMES) != WINDOW_FRAMES:
                raise ValueError("Socket model must consume complete five-second windows")
            # Quality-only checkpoints are valid.  Override fields are emitted
            # as null and explicitly marked unavailable; a checkpoint may only
            # expose them when it was trained with observed override targets.
            declared_overrides = getattr(self.predictor, "predict_overrides", None)
            self.override_outputs_available = (
                bool(declared_overrides) if declared_overrides is not None else None
            )
            label_metadata = getattr(self.predictor, "label_metadata", {}) or {}
            if label_metadata.get("synthetic_only") is True:
                raise ValueError(
                    "Synthetic/demo checkpoints are compatibility-only and cannot run in monitor-socket production mode"
                )
            self.diagnostic_only = not (
                label_metadata.get("scores_calibrated") is True
                and label_metadata.get("validated_with_real_data") is True
            )
        else:
            self.override_outputs_available = False
            self.diagnostic_only = True
        self._lock = threading.RLock()
        self._sessions: dict[str, dict[str, Any]] = {}
        self._initial_context_payloads: dict[str, dict[str, str]] = {}

    def _new_model_streamer(self, session_id: str) -> StreamingClassifier | None:
        if self.predictor is None:
            return None
        context_provider = None
        if getattr(self.predictor, "context_schema", None):
            context_provider = lambda start, end: self._model_context_for_window(session_id, start, end)
        return StreamingClassifier(self.predictor, context_provider=context_provider)

    @staticmethod
    def _validate_model_class_contract(predictor: Any, source: str) -> None:
        class_names = list(getattr(predictor, "class_names", ()))
        if class_names != list(MODEL_CLASS_NAMES):
            raise ValueError(
                f"{source} exposes invalid class_names {class_names!r}; "
                f"expected exactly {list(MODEL_CLASS_NAMES)!r}"
            )

    def _model_context_for_window(self, session_id: str, start: float, end: float) -> dict[str, Any]:
        with self._lock:
            job = self._sessions.get(session_id)
            entries = [] if job is None else list(job.get("_model_contexts", []))
        if not entries:
            return {}
        entries.sort(key=lambda item: item["position_seconds"])
        timeline = ContextTimeline(
            tuple(item["position_seconds"] for item in entries),
            tuple(item["context"] for item in entries),
        )
        return timeline.for_prediction_window(start, end)

    def _stream_context_for_window(self, session_id: str, start: float, end: float) -> dict[str, Any] | None:
        with self._lock:
            job = self._sessions.get(session_id)
            entries = [] if job is None else list(job.get("_stream_contexts", []))
        preceding = [item for item in entries if item["position_seconds"] <= start]
        if preceding:
            return max(preceding, key=lambda item: item["position_seconds"])["context"]
        inside = [item for item in entries if start <= item["position_seconds"] < end]
        if not inside:
            return None
        return min(inside, key=lambda item: item["position_seconds"])["context"]

    @staticmethod
    def _quality_for_window(
        job: dict[str, Any], start_seconds: float, end_seconds: float
    ) -> tuple[dict[str, Any] | None, str]:
        """Resolve one stable ground-truth label for a complete audio window.

        A label must be known at or before the window start. If two different
        labels occur inside the window, the sample is deliberately rejected as
        mixed instead of assigning an arbitrary target.
        """
        if int(job.get("ai_mode", 0)) != 1:
            return None, "ai_mode_not_learning"
        entries = sorted(job.get("_quality_annotations", []), key=lambda item: item["position_seconds"])
        before = [item for item in entries if item["position_seconds"] <= start_seconds]
        if not before:
            return None, "missing_quality_classification"
        selected = before[-1]
        inside = [
            item for item in entries
            if start_seconds < item["position_seconds"] < end_seconds
        ]
        scores = {selected["quality_score"], *(item["quality_score"] for item in inside)}
        if len(scores) != 1:
            return None, "mixed_quality_classification"
        return selected, "eligible"

    @staticmethod
    def _record_quality_annotation(
        job: dict[str, Any], raw_context: dict[str, Any], payload: dict[str, Any]
    ) -> None:
        normalized = _quality_from_context(raw_context)
        if normalized is None:
            return
        label, score, label_index = normalized
        position = payload.get("positionSeconds")
        if (
            not isinstance(position, (int, float))
            or isinstance(position, bool)
            or not math.isfinite(float(position))
            or float(position) < 0
        ):
            # Keep the received quality in the status, but never attach it to
            # an audio window without a source timeline position.
            job["latest_quality_classification"] = label
            job["latest_quality_score"] = score
            job["latest_quality_label_index"] = label_index
            job["quality_classification_error"] = "qualityClassification requires positionSeconds"
            return
        annotation = {
            "position_seconds": float(position),
            "quality_classification": label,
            "quality_score": score,
            "quality_label_index": label_index,
            "sequence": payload.get("sequence"),
        }
        job.setdefault("_quality_annotations", []).append(annotation)
        job["latest_quality_classification"] = label
        job["latest_quality_score"] = score
        job["latest_quality_label_index"] = label_index
        job["quality_classification_error"] = None
        if label not in job["quality_labels"]:
            job["quality_labels"].append(label)
        job["quality_label_scores"][label] = score

    def _public_job(self, job: dict[str, Any]) -> dict[str, Any]:
        return {
            key: value for key, value in job.items()
            if key != "pending_audio" and not key.startswith("_")
        }

    def on_start(self, payload: dict[str, Any]) -> str:
        session_id = str(payload["sessionId"])
        if int(payload.get("aiMode", 1)) == 2 and self.require_inference_model and self.predictor is None:
            raise ValueError("aiMode=2 requires a non-synthetic classification checkpoint")
        with self._lock:
            if session_id in self._sessions:
                return "accepted"
            session_dir = self.root / session_id
            if session_dir.exists():
                if not session_dir.is_dir():
                    raise ValueError("existing socket training session is not a directory")
                job = self._restore_session(session_dir, session_id, payload)
                Path(job["audio_windows_output"]).mkdir(parents=True, exist_ok=True)
                self._sessions[session_id] = job
                self._initial_context_payloads[session_id] = self._load_initial_contexts(
                    Path(job["initial_context_output"]), session_id
                )
                self._write_status(job)
                return "accepted"
            session_dir.mkdir(parents=True, exist_ok=False)
            job = {
                "listener_id": session_id,
                "session_id": session_id,
                "status": "starting",
                "pid": os.getpid(),
                "origin": payload.get("origin"),
                "machine_id": payload.get("machineId"),
                "execution_id": payload.get("executionId"),
                "rtsp_url": self._redact_url(str(payload["url"])),
                "transport": self.transport,
                "ai_mode": int(payload.get("aiMode", 1)),
                "learning_session": int(payload.get("aiMode", 1)) == 1,
                "model_family": "CNN1D-VAE",
                "training_policy": "continuous_capture_then_batch",
                "training_state": "not_started" if int(payload.get("aiMode", 1)) == 1 else "not_applicable",
                "training_message": None,
                "training_job_id": None,
                "min_training_seconds": MIN_TRAINING_SECONDS,
                "minimum_labeled_windows": self.minimum_labeled_windows,
                "training_ready": False,
                "labeled_windows": 0,
                "checkpoint_contract": _checkpoint_contract(),
                "session_dir": str(session_dir),
                "output": str(session_dir / "live_predictions.jsonl"),
                "metadata_output": str(session_dir / "session.metadata.json"),
                "log": str(session_dir / "listener.log"),
                "metadata_stream_output": str(session_dir / "stream_metadata.jsonl"),
                "metadata_status_output": str(session_dir / "metadata.status.json"),
                "metadata_log": str(session_dir / "metadata.listener.log"),
                "audio_windows_output": str(session_dir / "audio_windows"),
                "aligned_training_output": str(session_dir / "aligned_training.jsonl"),
                "socket_data_output": str(session_dir / "socket_data.jsonl"),
                "initial_context_output": str(session_dir / "initial_contexts.jsonl"),
                "context_output": str(session_dir / "contexts.jsonl"),
                "latest_context": None,
                "latest_context_error": None,
                "latest_model_context_error": None,
                "latest_raw_context": None,
                "latest_quality_classification": None,
                "latest_quality_score": None,
                "latest_quality_label_index": None,
                "quality_classification_error": None,
                "latest_events": [],
                "latest_context_position_seconds": None,
                "audio_frames": 0,
                "audio_chunks": 0,
                "audio_bytes_received": 0,
                "audio_windows": 0,
                "last_sequence": 0,
                "started_at": time.time(),
                "metadata_status": "starting",
                "metadata_return_code": None,
                "stop_received": False,
                "stop_received_at": None,
                "observed_windows": 0,
                "labeled_duration_seconds": 0,
                "metadata_messages": 0,
                "metadata_events": 0,
                "quality_labels": [],
                "quality_label_scores": {},
                "_quality_annotations": [],
                "metadata_snapshots": 0,
                "predictions": 0,
                "last_prediction": None,
                "model_error": None,
                "response_state": "not_started" if int(payload.get("aiMode", 1)) == 2 else "not_applicable",
                "response_chunks_enqueued": 0,
                "response_chunks_processed": 0,
                "response_queue_depth": 0,
                "pending_audio": bytearray(),
                "pending_audio_start_frame": None,
                "audio_alignment_discarded_chunks": 0,
                "_model_contexts": [],
                "_stream_contexts": [],
                "_model_streamer": None,
                "diagnostic_only": self.diagnostic_only,
                "override_outputs_available": self.override_outputs_available,
                "model_context_alignment": "not_started",
            }
            if self.predictor is not None:
                job["model_id"] = self.model_id
                job["checkpoint_file"] = str(self.checkpoint)
                job["model_family"] = getattr(self.predictor, "model_family", "CNN1D-VAE")
                job["model_class_names"] = list(getattr(self.predictor, "class_names", ()))
                job["model_device"] = str(getattr(self.predictor, "device", "unknown"))
                job["model_context_used"] = bool(getattr(self.predictor, "context_schema", None))
                job["checkpoint_contract"] = {
                    **job["checkpoint_contract"],
                    "model_family": job["model_family"],
                    "class_names": job["model_class_names"],
                    "context_used_by_model": job["model_context_used"],
                }
            Path(job["audio_windows_output"]).mkdir(parents=True, exist_ok=True)
            # Learning sessions only capture ground-truth annotations.  A
            # classifier is created for Automatic/inference sessions so a
            # prediction can never be mistaken for a training target.
            job["_model_streamer"] = (
                self._new_model_streamer(session_id)
                if int(job["ai_mode"]) == 2
                else None
            )
            self._sessions[session_id] = job
            self._initial_context_payloads[session_id] = {}
            if int(job["ai_mode"]) == 2 and job.get("_model_streamer") is not None:
                self.inference_coordinator.register(session_id)
                job["response_state"] = "ready"
            self._write_status(job)
        return "accepted"

    def _restore_session(self, session_dir: Path, session_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        metadata_path = session_dir / "session.metadata.json"
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("existing socket training session metadata is invalid") from exc
        if not isinstance(metadata, dict) or metadata.get("session_id") != session_id:
            raise ValueError("existing socket training session identity conflict")
        if metadata.get("status") in {"stopped", "completed"}:
            raise ValueError("socket training session already ended")

        expected = {
            "origin": payload.get("origin"),
            "machine_id": payload.get("machineId"),
            "execution_id": payload.get("executionId"),
            "rtsp_url": self._redact_url(str(payload["url"])),
        }
        for key, value in expected.items():
            stored = metadata.get(key)
            if stored is not None and stored != value:
                raise ValueError("existing socket training session identity conflict")

        job = dict(metadata)
        job.update({
            "listener_id": session_id,
            "session_id": session_id,
            "status": "starting",
            "pid": os.getpid(),
            "origin": expected["origin"],
            "machine_id": expected["machine_id"],
            "execution_id": expected["execution_id"],
            "rtsp_url": expected["rtsp_url"],
            "transport": self.transport,
            "ai_mode": int(payload.get("aiMode", job.get("ai_mode", 1))),
            "learning_session": int(payload.get("aiMode", job.get("ai_mode", 1))) == 1,
            "training_state": job.get(
                "training_state",
                "not_started" if int(payload.get("aiMode", job.get("ai_mode", 1))) == 1 else "not_applicable",
            ),
            "training_message": job.get("training_message"),
            "training_job_id": job.get("training_job_id"),
            "session_dir": str(session_dir),
            "output": str(session_dir / "live_predictions.jsonl"),
            "metadata_output": str(session_dir / "session.metadata.json"),
            "log": str(session_dir / "listener.log"),
            "metadata_stream_output": str(session_dir / "stream_metadata.jsonl"),
            "metadata_status_output": str(session_dir / "metadata.status.json"),
            "metadata_log": str(session_dir / "metadata.listener.log"),
            "audio_windows_output": str(session_dir / "audio_windows"),
            "aligned_training_output": str(session_dir / "aligned_training.jsonl"),
            "socket_data_output": str(session_dir / "socket_data.jsonl"),
            "initial_context_output": str(session_dir / "initial_contexts.jsonl"),
            "context_output": str(session_dir / "contexts.jsonl"),
            "latest_raw_context": job.get("latest_raw_context"),
            "latest_quality_classification": job.get("latest_quality_classification"),
            "latest_quality_score": job.get("latest_quality_score"),
            "latest_quality_label_index": job.get("latest_quality_label_index"),
            "quality_classification_error": job.get("quality_classification_error"),
            "latest_model_context_error": job.get("latest_model_context_error"),
            "_quality_annotations": [],
            "pending_audio": bytearray(),
            "pending_audio_start_frame": None,
            "metadata_status": "starting",
            "metadata_return_code": None,
            "stop_received": False,
            "stop_received_at": None,
            "_model_contexts": [],
            "_stream_contexts": [],
            "_model_streamer": None,
            "response_state": "not_started" if int(payload.get("aiMode", job.get("ai_mode", 1))) == 2 else "not_applicable",
            "response_chunks_enqueued": 0,
            "response_chunks_processed": 0,
            "response_queue_depth": 0,
            "diagnostic_only": job.get("diagnostic_only", self.diagnostic_only),
            "override_outputs_available": job.get(
                "override_outputs_available", self.override_outputs_available
            ),
            "model_context_alignment": "not_started",
        })
        job.pop("stopped_at", None)
        job["_model_streamer"] = (
            self._new_model_streamer(session_id)
            if int(job["ai_mode"]) == 2
            else None
        )
        if int(job["ai_mode"]) == 2 and job.get("_model_streamer") is not None:
            self.inference_coordinator.register(session_id)
            job["response_state"] = "ready"
        return job

    @staticmethod
    def _load_initial_contexts(path: Path, session_id: str) -> dict[str, str]:
        result: dict[str, str] = {}
        if not path.is_file():
            return result
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError) as exc:
            raise ValueError("existing initial context storage is unreadable") from exc
        for line in lines:
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError("existing initial context storage is invalid") from exc
            if not isinstance(payload, dict) or payload.get("sessionId") != session_id:
                raise ValueError("existing initial context storage has an invalid session")
            revision_id = payload.get("revisionId")
            if not isinstance(revision_id, str):
                raise ValueError("existing initial context storage has an invalid revision")
            serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False)
            previous = result.get(revision_id)
            if previous is not None and previous != serialized:
                raise ValueError("conflicting persisted initial context revision")
            result[revision_id] = serialized
        return result

    def on_initial_context(self, payload: dict[str, Any]) -> str:
        """Persist Analyzer baseline revisions without replacing a full snapshot."""
        session_id = str(payload["sessionId"])
        with self._lock:
            job = self._sessions.get(session_id)
            if job is None:
                raise ValueError("socket training session does not exist")
            revision_id = str(payload["revisionId"])
            serialized = json.dumps(
                payload,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
                allow_nan=False,
            )
            previous = self._initial_context_payloads.setdefault(session_id, {}).get(revision_id)
            if previous is not None:
                if previous != serialized:
                    raise ValueError("conflicting initial context revision")
                self._write_status(job)
                return "initialContextAccepted"
            _json_line(Path(job["initial_context_output"]), payload)
            self._initial_context_payloads[session_id][revision_id] = serialized
            job["initial_context_revisions"] = int(job.get("initial_context_revisions", 0)) + 1
            self._write_status(job)
        return "initialContextAccepted"

    def on_data(self, payload: dict[str, Any]) -> str:
        session_id = str(payload["sessionId"])
        with self._lock:
            job = self._sessions.get(session_id)
            if job is None:
                raise ValueError("socket training session does not exist")
            if job.get("stop_received") or job.get("stopped_at"):
                return "stopped"
            _json_line(Path(job["socket_data_output"]), payload)
            job["last_sequence"] = int(payload["sequence"])
            job["metadata_messages"] = int(job["metadata_messages"]) + 1
            data = payload.get("data")
            events_value = data.get("Events", data.get("events")) if isinstance(data, dict) else None
            events = [event for event in events_value if isinstance(event, dict)] if isinstance(events_value, list) else []
            # Do not erase the last real event when the following context
            # message contains an empty Events array.
            if events:
                job["latest_events"] = events
            job["metadata_events"] = int(job["metadata_events"]) + len(events)
            job["latest_context_position_seconds"] = payload.get("positionSeconds")
            if isinstance(data, dict):
                raw_context = data.get("Context", data.get("context"))
                # The current MachiningMonitor contract sends the complete
                # MachiningContext directly as data, without a Context wrapper.
                if raw_context is None and payload.get("kind") == "context":
                    raw_context = data
            else:
                raw_context = None
            _docker_log(
                self.logger,
                "CONTEXT_RECEIVED",
                {
                    "sessionId": session_id,
                    "sequence": payload.get("sequence"),
                    "kind": payload.get("kind"),
                    "positionSeconds": payload.get("positionSeconds"),
                    "aiMode": payload.get("aiMode"),
                    "contextPresent": isinstance(raw_context, dict),
                    "context": raw_context if isinstance(raw_context, dict) else None,
                    "dataKeys": sorted(data.keys()) if isinstance(data, dict) else [],
                },
            )
            if isinstance(raw_context, dict):
                job["latest_raw_context"] = raw_context
                # Validate the external value even when this is not a
                # learning session; only aiMode=1 can turn it into y.
                if _quality_from_context(raw_context) is not None:
                    if job.get("learning_session"):
                        self._record_quality_annotation(job, raw_context, payload)
                position = payload.get("positionSeconds")
                if (
                    isinstance(position, (int, float))
                    and not isinstance(position, bool)
                    and math.isfinite(float(position))
                    and float(position) >= 0
                ):
                    # Preserve the raw payload regardless of feature validity.
                    # A malformed/incomplete context is recorded as a reason
                    # for rejecting the aligned window; no value is invented.
                    try:
                        model_context = _model_context_from_socket_context(raw_context)
                    except (TypeError, ValueError) as exc:
                        job["latest_model_context_error"] = str(exc)
                    else:
                        job["latest_model_context_error"] = None
                        job["_model_contexts"].append({
                            "position_seconds": float(position),
                            "context": model_context,
                        })
                try:
                    context = _stream_context_from_socket_context(
                        raw_context, session_id=session_id, sequence=int(payload["sequence"])
                    )
                    build_stream_feature_vector(context)
                    job["latest_context"] = context
                    job["latest_context_error"] = None
                    if (
                        isinstance(position, (int, float))
                        and not isinstance(position, bool)
                        and math.isfinite(float(position))
                        and float(position) >= 0
                    ):
                        job["_stream_contexts"].append({
                            "position_seconds": float(position),
                            "context": context,
                        })
                    job["metadata_snapshots"] = int(job["metadata_snapshots"]) + 1
                    _json_line(Path(job["context_output"]), context)
                except (TypeError, ValueError) as exc:
                    job["latest_context"] = None
                    job["latest_context_error"] = str(exc)
            job["status"] = "receiving"
            job["metadata_status"] = "running"
            self._write_status(job)
        return "dataAccepted"

    def _process_inference_chunk(self, session_id: str, item: Any) -> None:
        """Run one queued audio chunk outside the socket reception path."""
        with self._lock:
            job = self._sessions.get(session_id)
            if job is None:
                return
            model_streamer = job.get("_model_streamer")
            if model_streamer is None or int(job.get("ai_mode", 0)) != 2:
                return

        try:
            if isinstance(item, dict):
                pcm = item.get("pcm16le")
                first_frame = item.get("firstFrame")
            else:
                pcm = item
                first_frame = None
            if not isinstance(pcm, (bytes, bytearray, memoryview)):
                raise ValueError("socket inference item has no pcm16le bytes")
            values = np.frombuffer(pcm, dtype="<i2")
            if values.size % CHANNELS:
                raise ValueError("socket audio chunk is not an integral number of stereo frames")
            try:
                model_results = model_streamer.push(
                    values.reshape(-1, CHANNELS), sample_rate=SAMPLE_RATE_HZ,
                    first_frame=first_frame,
                )
            except ValueError as exc:
                if "audio frame discontinuity" not in str(exc):
                    raise
                # A reconnect starts a new audio timeline.  Never join its
                # samples to an incomplete inference window from the old one.
                model_streamer.reset()
                model_results = model_streamer.push(
                    values.reshape(-1, CHANNELS), sample_rate=SAMPLE_RATE_HZ,
                    first_frame=first_frame,
                )
            with self._lock:
                job = self._sessions.get(session_id)
                if job is None:
                    return
                job["response_chunks_processed"] = int(job.get("response_chunks_processed", 0)) + 1
                job["response_queue_depth"] = self.inference_coordinator.queue_depth(session_id)
                job["response_state"] = "running"
                self._write_status(job)
            for result in model_results:
                prediction = {
                    **result,
                    "session_id": session_id,
                    "input_mode": "machining_monitor_socket",
                    "model_id": self.model_id,
                    "model_family": getattr(self.predictor, "model_family", "CNN1D-VAE"),
                    "checkpoint_file": str(self.checkpoint),
                    "context_alignment": (
                        "source_position_seconds_best_effort"
                        if getattr(self.predictor, "context_schema", None)
                        else "not_used_by_checkpoint"
                    ),
                    "override_outputs_available": self.override_outputs_available,
                    "diagnostic_only": self.diagnostic_only,
                }
                with self._lock:
                    job = self._sessions.get(session_id)
                    if job is None:
                        return
                    _json_line(Path(job["output"]), prediction)
                    job["predictions"] = int(job.get("predictions", 0)) + 1
                    job["last_prediction"] = prediction
                    job["response_queue_depth"] = self.inference_coordinator.queue_depth(session_id)
                    job["response_state"] = "running"
                    self._write_status(job)
                if self.result_callback is not None:
                    quality_classification = prediction.get("quality_classification")
                    if quality_classification is None:
                        quality_classification = prediction.get("predicted_class_index")
                    start_seconds = prediction.get("start_s")
                    end_seconds = prediction.get("end_s")
                    self.result_callback({
                        "sessionId": session_id,
                        "state": "result",
                        "startSeconds": start_seconds,
                        "endSeconds": end_seconds,
                        "firstFrame": (
                            int(round(float(start_seconds) * SAMPLE_RATE_HZ))
                            if isinstance(start_seconds, (int, float)) else None
                        ),
                        "endFrame": (
                            int(round(float(end_seconds) * SAMPLE_RATE_HZ))
                            if isinstance(end_seconds, (int, float)) else None
                        ),
                        "predictedClassIndex": prediction.get("predicted_class_index"),
                        "predictedLabel": prediction.get("predicted_label"),
                        "qualityClassification": quality_classification,
                        "spindleOverridePercent": (
                            prediction.get("spindle_override_percent")
                            if self.override_outputs_available is not False else None
                        ),
                        "feedOverridePercent": (
                            prediction.get("feed_override_percent")
                            if self.override_outputs_available is not False else None
                        ),
                        "confidence": prediction.get("confidence"),
                        "classProbabilities": prediction.get("class_probabilities", {}),
                        "modelId": prediction.get("model_id"),
                        "modelFamily": prediction.get("model_family"),
                        "contextAlignment": prediction.get("context_alignment"),
                        "contextAlignmentComplete": bool(
                            prediction.get("context_used")
                            and prediction.get("context_snapshot_available")
                        ),
                        "queueDepth": self.inference_coordinator.queue_depth(session_id),
                        "dataQuality": {
                            "audioComplete": True,
                            "sampleRateHz": SAMPLE_RATE_HZ,
                            "channels": CHANNELS,
                            "windowFrames": WINDOW_FRAMES,
                            "contextUsed": bool(prediction.get("context_used")),
                            "contextSnapshotAvailable": bool(
                                prediction.get("context_snapshot_available")
                            ),
                            "confidenceCalibrated": not bool(
                                prediction.get("confidence_uncalibrated", True)
                            ),
                        },
                        "overrideOutputsAvailable": self.override_outputs_available is not False,
                        "diagnosticOnly": self.diagnostic_only,
                        "predictionPolicy": "shadow" if self.diagnostic_only else "validated",
                    })
        except Exception as exc:
            with self._lock:
                job = self._sessions.get(session_id)
                if job is not None:
                    job["model_error"] = type(exc).__name__
                    job["response_state"] = "failed"
                    self._write_status(job)
            self.logger(f"Socket model inference failed for session {session_id}: {type(exc).__name__}")

    def on_audio(self, chunk: dict[str, Any]) -> None:
        session_id = str(chunk["sessionId"])
        pcm = chunk.get("pcm16le")
        if not isinstance(pcm, (bytes, bytearray, memoryview)):
            raise ValueError("socket audio chunk must contain pcm16le bytes")
        if chunk.get("sampleRateHz", SAMPLE_RATE_HZ) != SAMPLE_RATE_HZ:
            raise ValueError("socket audio must be 44100 Hz; no resampling is performed")
        if chunk.get("channelCount", CHANNELS) != CHANNELS:
            raise ValueError("socket audio must be stereo; no channel conversion is performed")
        if len(pcm) % (CHANNELS * SAMPLE_BYTES):
            raise ValueError("socket audio chunk contains an incomplete stereo PCM frame")
        with self._lock:
            job = self._sessions.get(session_id)
            if job is None:
                return
            if job.get("stop_received") or job.get("stopped_at"):
                return
            if int(job.get("ai_mode", 0)) == 0:
                # aiMode=None is a registration-only session.  Do not buffer,
                # persist or enqueue audio for the model in this mode.
                job["status"] = "registered"
                self._write_status(job)
                return
            pending: bytearray = job["pending_audio"]
            first_frame = chunk.get("firstFrame")
            if (
                isinstance(first_frame, bool)
                or not isinstance(first_frame, int)
                or first_frame < 0
            ):
                first_frame = None
            pending_frames = len(pending) // (CHANNELS * SAMPLE_BYTES)
            expected_frame = (
                job.get("pending_audio_start_frame") + pending_frames
                if job.get("pending_audio_start_frame") is not None else None
            )
            if first_frame is not None and expected_frame is not None and first_frame != expected_frame:
                # Do not join audio across a source discontinuity/reconnect.
                # The incomplete tail is explicitly discarded and audited.
                pending.clear()
                job["pending_audio_start_frame"] = None
                job["audio_alignment_discarded_chunks"] = int(
                    job.get("audio_alignment_discarded_chunks", 0)
                ) + 1
            if not pending and first_frame is not None:
                job["pending_audio_start_frame"] = first_frame
            pending.extend(bytes(pcm))
            job["audio_chunks"] = int(job["audio_chunks"]) + 1
            job["audio_bytes_received"] = int(job["audio_bytes_received"]) + len(pcm)
            if int(job.get("ai_mode", 0)) == 2 and job.get("_model_streamer") is not None:
                if self.inference_coordinator.enqueue(
                    session_id, bytes(pcm), first_frame=first_frame
                ):
                    job["response_chunks_enqueued"] = int(job.get("response_chunks_enqueued", 0)) + 1
                    job["response_queue_depth"] = self.inference_coordinator.queue_depth(session_id)
            while len(pending) >= WINDOW_BYTES:
                payload = bytes(pending[:WINDOW_BYTES])
                del pending[:WINDOW_BYTES]
                index = int(job["audio_windows"])
                start_frame = job.get("pending_audio_start_frame")
                if start_frame is None:
                    start_frame = index * WINDOW_FRAMES
                start_frame = int(start_frame)
                start_seconds = start_frame / SAMPLE_RATE_HZ
                end_seconds = start_seconds + 5.0
                wav_path = Path(job["audio_windows_output"]) / f"window_{index:06d}_{start_seconds:.3f}_{end_seconds:.3f}.wav"
                with wave.open(str(wav_path), "wb") as writer:
                    writer.setnchannels(CHANNELS)
                    writer.setsampwidth(SAMPLE_BYTES)
                    writer.setframerate(SAMPLE_RATE_HZ)
                    writer.writeframes(payload)
                context = self._stream_context_for_window(session_id, start_seconds, end_seconds)
                model_context = self._model_context_for_window(
                    session_id, start_seconds, end_seconds
                )
                quality_annotation, quality_status = self._quality_for_window(
                    job, start_seconds, end_seconds
                )
                context_alignment_complete = bool(model_context)
                training_eligible = (
                    quality_status == "eligible"
                    and context_alignment_complete
                    and job.get("ai_mode") == 1
                )
                if quality_status == "eligible" and not context_alignment_complete:
                    training_label_status = "missing_or_unaligned_context"
                else:
                    training_label_status = quality_status
                row = {
                    "window_start_seconds": start_seconds,
                    "window_end_seconds": end_seconds,
                    "audio_wav_file": str(Path("audio_windows") / wav_path.name),
                    "context": context,
                    "model_context": model_context,
                    "source_context": job.get("latest_raw_context"),
                    "context_error": job.get("latest_context_error") if context is None else None,
                    "model_context_error": (
                        job.get("latest_model_context_error") if not context_alignment_complete else None
                    ),
                    "context_alignment_complete": context_alignment_complete,
                    "events": list(job.get("latest_events", [])),
                    "context_position_seconds": job.get("latest_context_position_seconds"),
                    "session_id": session_id,
                    "sequence": job.get("last_sequence"),
                    "ai_mode": job.get("ai_mode"),
                    "learning_session": job.get("learning_session", False),
                    "quality_classification": (
                        quality_annotation["quality_classification"]
                        if quality_annotation is not None else None
                    ),
                    "quality_score": (
                        quality_annotation["quality_score"]
                        if quality_annotation is not None else None
                    ),
                    "quality_label_index": (
                        quality_annotation["quality_label_index"]
                        if quality_annotation is not None else None
                    ),
                    "training_label_status": training_label_status,
                    "training_eligible": training_eligible,
                    "discard_reason": None if training_eligible else training_label_status,
                }
                _json_line(Path(job["aligned_training_output"]), row)
                job["audio_windows"] = index + 1
                job["audio_frames"] = int(job["audio_frames"]) + WINDOW_FRAMES
                remaining_frames = len(pending) // (CHANNELS * SAMPLE_BYTES)
                job["pending_audio_start_frame"] = (
                    start_frame + WINDOW_FRAMES if remaining_frames else None
                )
                job["observed_windows"] = int(job["observed_windows"]) + 1
                if training_eligible:
                    job["labeled_windows"] = int(job["labeled_windows"]) + 1
                    job["labeled_duration_seconds"] = int(job["labeled_windows"]) * 5
                    job["training_ready"] = (
                        int(job["labeled_windows"]) >= int(job["minimum_labeled_windows"])
                    )
            job["status"] = "receiving"
            job["metadata_status"] = "running"
            self._write_status(job)

    def on_response(self, response: dict[str, Any]) -> None:
        """Log responses emitted by the Analyzer back to MachiningMonitor."""
        payload = response.get("payload")
        session_id = payload.get("sessionId") if isinstance(payload, dict) else None
        if not isinstance(session_id, str):
            _docker_log(self.logger, "RESPONSE_SENT", response)
            return
        with self._lock:
            job = self._sessions.get(session_id)
            if job is None:
                return
            _docker_log(self.logger, "RESPONSE_SENT", response)

    def on_stop(self, payload: dict[str, Any]) -> str | dict[str, Any]:
        session_id = str(payload["sessionId"])
        training_response: dict[str, Any] | None = None
        session_dir: Path | None = None
        learning = False
        with self._lock:
            job = self._sessions.get(session_id)
            if job is not None:
                job["status"] = "stopped"
                job["metadata_status"] = "stopped"
                job["stop_received"] = True
                job["stop_received_at"] = time.time()
                job["stopped_at"] = time.time()
                session_dir = Path(job["session_dir"])
                learning = int(job.get("ai_mode", 0)) == 1
                self._write_status(job)
            self._initial_context_payloads.pop(session_id, None)
        self.inference_coordinator.close_session(session_id)
        if learning and session_dir is not None and self.training_coordinator is not None:
            training_response = self.training_coordinator.enqueue(session_id, session_dir, 1)
            with self._lock:
                job = self._sessions.get(session_id)
                if job is not None:
                    job["training_state"] = training_response.get("trainingState", "queued")
                    job["training_message"] = "Session queued for post-stop training"
                    self._write_status(job)
        if training_response is not None:
            return {
                "state": "stopped",
                **{key: value for key, value in training_response.items() if key != "state"},
            }
        return "stopped"

    def wait_for_response_idle(self, session_id: str) -> None:
        """Wait until queued aiMode=2 audio has been processed (tests/shutdown)."""
        self.inference_coordinator.wait_for_idle(session_id)

    def close(self, *, wait: bool = False) -> None:
        """Close the response worker owned by this bridge."""
        self.inference_coordinator.close(wait=wait)

    def update_training_status(self, session_id: str, values: dict[str, Any]) -> None:
        """Publish coordinator state in the session metadata atomically."""
        with self._lock:
            job = self._sessions.get(session_id)
            if job is None:
                return
            _docker_log(
                self.logger,
                "TRAINING",
                {
                    "sessionId": session_id,
                    "state": values.get("training_state"),
                    "message": values.get("training_message"),
                    "details": values,
                },
            )
            job.update(values)
            self._write_status(job)

    def promote_checkpoint(self, checkpoint: Path) -> None:
        """Load a completed checkpoint for future aiMode=2 sessions."""
        checkpoint = Path(checkpoint).expanduser().resolve()
        if self.model_id is None or not checkpoint.is_file():
            raise ValueError("a loaded CNN model and a valid checkpoint are required for promotion")
        from model_registry import load_runtime

        runtime = load_runtime(
            self.model_id,
            checkpoint,
            "classification",
            device=self.device,
            context_provider=lambda _start, _end: {},
        )
        predictor = runtime.engine
        self._validate_model_class_contract(predictor, "promoted checkpoint")
        if getattr(predictor, "sample_rate", SAMPLE_RATE_HZ) != SAMPLE_RATE_HZ:
            raise ValueError("promoted checkpoint must consume 44100 Hz audio")
        if getattr(predictor, "valid_frames", WINDOW_FRAMES) != WINDOW_FRAMES:
            raise ValueError("promoted checkpoint must consume complete five-second windows")
        with self._lock:
            self.predictor = predictor
            self.checkpoint = checkpoint
            self.override_outputs_available = bool(getattr(predictor, "predict_overrides", False))
            label_metadata = getattr(predictor, "label_metadata", {}) or {}
            self.diagnostic_only = not (
                label_metadata.get("scores_calibrated") is True
                and label_metadata.get("validated_with_real_data") is True
            )

    def status(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._sessions.get(session_id)
            if job is None:
                raise FileNotFoundError("No existe la sesión de entrenamiento del socket")
            return self._public_job(job)

    def active(self) -> dict[str, Any] | None:
        with self._lock:
            for job in reversed(list(self._sessions.values())):
                if job.get("status") not in {"stopped", "completed"}:
                    return self._public_job(job)
        return None

    @staticmethod
    def _redact_url(url: str) -> str:
        from urllib.parse import urlsplit, urlunsplit
        parsed = urlsplit(url)
        host = parsed.hostname or "<invalid-host>"
        if parsed.port:
            host += f":{parsed.port}"
        return urlunsplit((parsed.scheme, host, parsed.path, parsed.query, ""))

    def _write_status(self, job: dict[str, Any]) -> None:
        path = Path(job["metadata_output"])
        safe = self._public_job(job)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_name: str | None = None
        try:
            # A unique temporary file avoids collisions with a reader or with
            # another status write on Windows. The target is replaced only
            # after the complete JSON document has been closed.
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=path.parent,
                prefix=f"{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temporary_name = handle.name
                handle.write(json.dumps(safe, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
            last_error: OSError | None = None
            for attempt in range(5):
                try:
                    os.replace(temporary_name, path)
                    last_error = None
                    break
                except PermissionError as exc:
                    last_error = exc
                    if attempt == 4:
                        raise
                    time.sleep(0.02 * (attempt + 1))
            if last_error is not None:
                raise last_error
            temporary_name = None
        finally:
            if temporary_name:
                try:
                    Path(temporary_name).unlink(missing_ok=True)
                except OSError:
                    pass

    async def on_audio_async(self, chunk: dict[str, Any]) -> None:
        """Keep synchronous file/model work outside the socket event loop."""
        await asyncio.to_thread(self.on_audio, chunk)


__all__ = ["SocketTrainingBridge"]
