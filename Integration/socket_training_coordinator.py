"""Export labelled socket sessions and run CNN1D-VAE training off the socket loop.

The socket is deliberately only a capture/inference transport.  This module
turns a stopped ``aiMode=1`` session into the repository's recorded-quality
dataset format and runs the existing training entry point in a worker thread.
It never invents a machine state, quality label, or context value.  On a clean
training root it bootstraps the first three source recordings into train,
validation, and test so a fresh installation can initialize its split table
without manual file creation.
"""
from __future__ import annotations

import csv
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
from queue import Empty, Queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable
import wave

from Dataset.Preprocessing.build_segments import build_dataset_segments
from Dataset.Preprocessing.fourclass_data import (
    RECORDED_MODEL_CLASS_NAMES,
    RECORDED_MODEL_SCORES,
    load_recorded_quality,
)
from Integration.socket_training_bridge import _quality_from_context


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_RATE_HZ = 44100
CHANNELS = 2
SAMPLE_WIDTH = 2
WINDOW_FRAMES = SAMPLE_RATE_HZ * 5
FRAME_BYTES = CHANNELS * SAMPLE_WIDTH
SPLIT_FIELDS = ("recording_id", "source_recording_id", "split")


def _env_float(name: str, default: float) -> float:
    try:
        value = float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


PROMOTION_MIN_VALIDATION_MACRO_F1 = _env_float("MODEL_MIN_VALIDATION_MACRO_F1", 0.50)
PROMOTION_MIN_TEST_MACRO_F1 = _env_float("MODEL_MIN_TEST_MACRO_F1", 0.50)
PROMOTION_REQUIRE_ALL_EVAL_CLASSES = os.getenv(
    "MODEL_REQUIRE_ALL_EVAL_CLASSES", "true"
).strip().casefold() not in {"0", "false", "no", "off"}
VALID_SPLITS = {"train", "val", "test", "exclude"}
PROMOTION_SPLITS = ("val", "test")
# A model serving the monitor socket must expose the complete quality enum.
# ``Unclassified`` (score 0) is an annotation state, not a trainable output.
EXPECTED_RECORDED_CLASS_NAMES = tuple(RECORDED_MODEL_CLASS_NAMES)

_STRATEGY_NAMES = {
    0: "Unknown", 1: "Roughing", 2: "SemiFinishing", 3: "Finishing",
    4: "RestMachining", 5: "HighFeedMilling", 6: "CopyMilling", 20: "RasterAreaClearance",
    21: "OffsetAreaClearance", 22: "Vortex", 23: "IMachining", 30: "FaceMilling",
    31: "PocketMilling", 32: "ProfileMilling", 33: "SlotMilling", 34: "ChamferMachining",
    35: "Pattern", 40: "Raster", 41: "Offset", 42: "RasterFlat", 43: "OffsetFlat",
    44: "ConstantZ", 45: "HybridFinishing", 46: "ConstantStepover", 47: "Radial",
    48: "Spiral", 49: "HelicalFinishing", 50: "Morphed", 51: "PencilCorner",
    52: "ParallelPencil", 53: "CornerRestFinishing", 60: "SinglePeck", 61: "DeepDrill",
    62: "BreakChip", 63: "Profile", 64: "Helical", 65: "Boring", 66: "Reaming",
    67: "RigidTapping", 68: "ThreadMilling", 99: "Other",
}
_WORKPIECE_MATERIAL_NAMES = {
    0: "Unknown", 1: "Steel", 2: "CarbonSteel", 3: "AlloySteel", 4: "ToolSteel",
    5: "StainlessSteel", 20: "CastIron", 30: "Aluminium", 31: "Copper", 32: "Brass",
    33: "Bronze", 50: "Graphite", 51: "Plastic", 99: "Other",
}
_TOOL_TYPE_NAMES = {
    0: "Unknown", 1: "EndMill", 2: "FaceMill", 3: "BallNoseEndMill", 4: "Drill",
    5: "Reamer", 6: "Tap", 7: "ThreadMill", 8: "BoringTool", 9: "TurningTool",
    10: "GroovingTool", 11: "PartingTool", 12: "ThreadingTool", 13: "ChamferMill",
    14: "Countersink", 15: "Saw", 16: "GrindingWheel", 99: "Other",
}
_TOOL_MATERIAL_NAMES = {
    0: "Unknown", 1: "HighSpeedSteel", 2: "CobaltHighSpeedSteel", 20: "CementedCarbide",
    30: "CubicBoronNitride", 31: "PolycrystallineDiamond", 99: "Other",
}


def _finite_position(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) and value >= 0 else None


def _value(mapping: object, *names: str) -> Any:
    if not isinstance(mapping, dict):
        return None
    for name in names:
        if name in mapping and mapping[name] is not None:
            return mapping[name]
    return None


def _enum_or_value(value: Any, names: dict[int, str]) -> Any:
    if isinstance(value, int) and not isinstance(value, bool):
        return names.get(value, value)
    return value


def _canonical_context(raw: object) -> dict[str, Any]:
    """Adapt known socket key casing without deriving missing measurements."""
    if not isinstance(raw, dict):
        return {}
    if isinstance(raw.get("Parameters"), dict) or isinstance(raw.get("Tool"), dict):
        result = dict(raw)
        result.pop("qualityClassification", None)
        result.pop("QualityClassification", None)
        return result

    tool = _value(raw, "tool", "Tool") or {}
    parameters = _value(raw, "parameters", "Parameters") or {}
    spindle = _value(parameters, "spindleSpeed", "SpindleSpeed") or {}
    feed = _value(parameters, "feedRate", "FeedRate") or {}
    result: dict[str, Any] = {}
    for target, names in {
        "PartMaterial": ("partMaterialDesignation", "partMaterial", "PartMaterial"),
        "Operation": ("operation", "Operation"),
        "Strategy": ("strategy", "Strategy"),
    }.items():
        value = _value(raw, *names)
        if value is not None:
            if target == "Strategy":
                value = _enum_or_value(value, _STRATEGY_NAMES)
            elif target == "PartMaterial":
                value = _enum_or_value(value, _WORKPIECE_MATERIAL_NAMES)
            result[target] = value
    normalized_tool: dict[str, Any] = {}
    for target, names in {
        "Type": ("toolTypeDesignation", "toolType", "Type"),
        "Material": ("toolMaterialDesignation", "toolMaterial", "Material"),
        "DiameterMm": ("toolDiameterMm", "diameterMm", "DiameterMm"),
        "Flutes": ("toolTeethCount", "flutes", "Flutes"),
    }.items():
        value = _value(tool, *names) if isinstance(tool, dict) else None
        if value is None:
            value = _value(raw, *names)
        if value is not None:
            if target == "Type":
                value = _enum_or_value(value, _TOOL_TYPE_NAMES)
            elif target == "Material":
                value = _enum_or_value(value, _TOOL_MATERIAL_NAMES)
            normalized_tool[target] = value
    if normalized_tool:
        result["Tool"] = normalized_tool
    normalized_parameters: dict[str, dict[str, Any]] = {}
    for target, source in (("SpindleSpeed", spindle), ("FeedRate", feed)):
        values: dict[str, Any] = {}
        names = (
            ("ProgrammedRpm", ("programmedRpm", "programmedSpindleRpm", "ProgrammedRpm")),
            ("AdjustmentPercent", ("adjustmentPercent", "spindleOverridePercent", "AdjustmentPercent")),
            ("AdjustedRpm", ("adjustedRpm", "adjustedSpindleRpm", "AdjustedRpm")),
        ) if target == "SpindleSpeed" else (
            ("ProgrammedMmPerMin", ("programmedMmPerMin", "programmedFeedMmPerMin", "ProgrammedMmPerMin")),
            ("AdjustmentPercent", ("adjustmentPercent", "feedOverridePercent", "AdjustmentPercent")),
            ("AdjustedMmPerMin", ("adjustedMmPerMin", "adjustedFeedMmPerMin", "AdjustedMmPerMin")),
        )
        for field, aliases in names:
            value = _value(source, *aliases)
            if value is None:
                value = _value(raw, *aliases, field)
            if value is not None:
                values[field] = value
        if values:
            normalized_parameters[target] = values
    if normalized_parameters:
        result["Parameters"] = normalized_parameters
    return result


def _machine_state(raw: object) -> str | None:
    """Return the dataset's machining-activity state from the socket contract.

    MachiningMonitor separates controller execution state from physical
    activity: ``MachineState.Running`` is numeric value 2, while
    ``MachineActivity.Machining`` is numeric value 3.  The recorded-quality
    dataset field is historically named ``machine_state`` but means the
    physical machining activity, so it must use ``machineActivity`` when the
    typed socket contract is present.
    """
    if not isinstance(raw, dict):
        return None
    activity = _value(raw, "machineActivity", "MachineActivity", "machine_activity")
    if isinstance(activity, int) and not isinstance(activity, bool):
        return "machining" if activity == 3 else None
    if isinstance(activity, str) and activity.strip():
        return "machining" if activity.strip().casefold() == "machining" else None
    value = _value(raw, "machineState", "MachineState", "machine_state")
    return value.strip().lower() if isinstance(value, str) and value.strip() else None


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_number}: expected JSON object")
        rows.append(value)
    return rows


def _atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                        prefix=path.name + ".", suffix=".tmp", delete=False) as handle:
            temporary = handle.name
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary:
            Path(temporary).unlink(missing_ok=True)


def _atomic_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent,
                                        prefix=path.name + ".", suffix=".tmp", delete=False) as handle:
            temporary = handle.name
            handle.writelines(lines)
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary:
            Path(temporary).unlink(missing_ok=True)


def _aligned_training_export(session_dir: Path) -> tuple[dict[float, dict[str, Any]], dict[float, dict[str, Any]]]:
    """Read window-level labels when the bridge already aligned them to audio.

    Some historical socket captures repeated ``positionSeconds=0`` while the
    bridge still persisted the correct per-window information in
    ``aligned_training.jsonl``.  Prefer that aligned artifact so a changing
    quality label is never silently propagated to the whole recording.
    """
    path = session_dir / "aligned_training.jsonl"
    if not path.is_file():
        return {}, {}
    contexts: dict[float, dict[str, Any]] = {}
    annotations: dict[float, dict[str, Any]] = {}
    for row in _jsonl(path):
        if row.get("training_eligible") is not True:
            continue
        position = _finite_position(row.get("window_start_seconds"))
        raw = row.get("source_context")
        if position is None or not isinstance(raw, dict):
            continue
        try:
            quality = _quality_from_context(raw)
        except ValueError:
            continue
        score = row.get("quality_score")
        if quality is None or isinstance(score, bool) or not isinstance(score, int) or quality[1] != score:
            continue
        context = _canonical_context(raw)
        if context:
            contexts[position] = context
        annotations[position] = {
            "timestamp_seconds": position,
            "machine_state": _machine_state(raw),
            "quality": quality[1],
            "quality_classification": quality[0],
        }
    return contexts, annotations


def _promotion_blockers(metrics_path: Path | dict[str, Any]) -> list[str]:
    """Return explicit reasons why a trained checkpoint cannot be promoted."""
    if isinstance(metrics_path, dict):
        metrics = metrics_path
    else:
        try:
            metrics = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return [f"cannot read metrics: {type(exc).__name__}"]
    if not isinstance(metrics, dict):
        return ["metrics must be a JSON object"]

    class_names = metrics.get("class_names")
    label_counts = metrics.get("label_counts")
    blockers: list[str] = []
    if not isinstance(class_names, list) or not class_names or not all(isinstance(name, str) for name in class_names):
        return ["metrics.class_names is missing or invalid"]
    if not isinstance(label_counts, dict):
        return ["metrics.label_counts is missing or invalid"]
    if class_names != list(EXPECTED_RECORDED_CLASS_NAMES):
        return [
            "metrics.class_names must be exactly the seven recorded quality classes "
            f"{list(EXPECTED_RECORDED_CLASS_NAMES)!r}; got {class_names!r}"
        ]
    # A checkpoint is not promoted only because its labels have the right
    # names.  It must also have an evaluation set that can measure every class
    # and a useful macro-F1.  Otherwise a one-epoch/majority-class model can
    # become current and return a confident but wrong class (for example 7 for
    # an input labelled 5/Excellent).
    for split_name, metric_key, minimum in (
        ("validation", "validation", PROMOTION_MIN_VALIDATION_MACRO_F1),
        ("test", "test", PROMOTION_MIN_TEST_MACRO_F1),
    ):
        split_metrics = metrics.get(metric_key)
        if not isinstance(split_metrics, dict):
            # Keep compatibility with old diagnostic metrics that did not
            # persist the detailed evaluation object.
            continue
        macro_f1 = split_metrics.get("macro_f1")
        if not isinstance(macro_f1, (int, float)) or not math.isfinite(float(macro_f1)):
            blockers.append(f"{split_name}.macro_f1 is missing or invalid")
        elif float(macro_f1) < minimum:
            blockers.append(
                f"{split_name}.macro_f1={float(macro_f1):.4f} is below the minimum {minimum:.4f}"
            )
        if PROMOTION_REQUIRE_ALL_EVAL_CLASSES:
            per_class = split_metrics.get("per_class")
            if isinstance(per_class, list) and len(per_class) == len(class_names):
                missing = [
                    class_names[index]
                    for index, item in enumerate(per_class)
                    if not isinstance(item, dict) or int(item.get("support", 0) or 0) < 1
                ]
                if missing:
                    blockers.append(
                        f"{split_name} has no ground-truth samples for classes {missing!r}"
                    )
    return blockers


def _split_label_counts(rows: list[dict[str, Any]], class_names: list[str]) -> dict[str, list[int]]:
    """Count the actual recorded labels in each split before training starts.

    The training entry point can evaluate a non-empty split even when that split
    contains only a subset of the configured classes.  That produces a valid
    looking checkpoint with a meaningless validation/test score.  Keep this
    preflight independent from the model so the coordinator can reject that
    dataset before spending GPU time.
    """
    counts = {split: [0] * len(class_names) for split in ("train", "val", "test")}
    for row in rows:
        split = row.get("split")
        if split not in counts:
            continue
        try:
            index = int(row["label_index"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid label_index in {split} dataset row") from exc
        if not 0 <= index < len(class_names):
            raise ValueError(f"label_index {index} is outside the configured class space")
        counts[split][index] += 1
    return counts


def _evaluation_coverage_blockers(
    rows: list[dict[str, Any]], class_names: list[str]
) -> tuple[list[str], dict[str, list[int]]]:
    """Return missing-class blockers and counts for the evaluation splits."""
    counts = _split_label_counts(rows, class_names)
    if not PROMOTION_REQUIRE_ALL_EVAL_CLASSES:
        return [], counts
    blockers = []
    for split in PROMOTION_SPLITS:
        missing = [
            class_names[index]
            for index, count in enumerate(counts[split])
            if count < 1
        ]
        if missing:
            blockers.append(
                f"{split} is missing recorded quality classes {missing!r}; "
                "add labelled source recordings before training"
            )
    return blockers, counts


class SocketSessionExporter:
    """Convert one stopped bridge directory into one recorded data folder."""

    def export(self, session_dir: Path, raw_root: Path) -> dict[str, Any]:
        session_dir = Path(session_dir).resolve()
        raw_root = Path(raw_root).resolve()
        metadata_path = session_dir / "session.metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        session_id = str(metadata.get("session_id") or session_dir.name)
        if not re.fullmatch(r"[0-9a-fA-F-]{8,}", session_id):
            raise ValueError("session_id is not a safe recording identifier")
        destination = raw_root / session_id
        destination.mkdir(parents=True, exist_ok=True)

        windows = sorted((session_dir / "audio_windows").glob("window_*.wav"))
        if not windows:
            raise ValueError("session has no complete five-second audio windows")
        audio_path = destination / "audio_000000.wav"
        temporary = destination / "audio_000000.wav.tmp"
        frame_count = 0
        with wave.open(str(temporary), "wb") as output:
            output.setnchannels(CHANNELS)
            output.setsampwidth(SAMPLE_WIDTH)
            output.setframerate(SAMPLE_RATE_HZ)
            for path in windows:
                with wave.open(str(path), "rb") as source:
                    header = (source.getframerate(), source.getnchannels(), source.getsampwidth(), source.getcomptype())
                    if header != (SAMPLE_RATE_HZ, CHANNELS, SAMPLE_WIDTH, "NONE") or source.getnframes() != WINDOW_FRAMES:
                        raise ValueError(f"{path}: expected one complete 44100 Hz stereo PCM16 five-second window")
                    payload = source.readframes(WINDOW_FRAMES)
                    if len(payload) != WINDOW_FRAMES * FRAME_BYTES:
                        raise ValueError(f"{path}: incomplete PCM payload")
                    output.writeframes(payload)
                    frame_count += WINDOW_FRAMES
        os.replace(temporary, audio_path)

        contexts: dict[float, dict[str, Any]] = {}
        annotations: dict[float, dict[str, Any]] = {}
        invalid_quality = 0
        for payload in _jsonl(session_dir / "socket_data.jsonl"):
            position = _finite_position(payload.get("positionSeconds"))
            data = payload.get("data")
            raw = None
            if isinstance(data, dict):
                raw = data.get("Context", data.get("context"))
                if raw is None and payload.get("kind") == "context":
                    raw = data
            if not isinstance(raw, dict) or position is None:
                continue
            context = _canonical_context(raw)
            if context:
                contexts[position] = context
            try:
                quality = _quality_from_context(raw)
            except ValueError:
                invalid_quality += 1
                continue
            if quality is not None:
                label, score, _ = quality
                annotation = {
                    "timestamp_seconds": position,
                    "machine_state": _machine_state(raw),
                    "quality": score,
                    "quality_classification": label,
                }
                # Playback may send a final Idle snapshot at the same
                # position as the machining snapshot.  It must not erase the
                # last valid Machining annotation for the recorded window.
                if position not in annotations or annotation["machine_state"] is not None:
                    annotations[position] = annotation

        aligned_contexts, aligned_annotations = _aligned_training_export(session_dir)
        if aligned_annotations:
            contexts.update(aligned_contexts)
            annotations = aligned_annotations

        context_document = {
            "schema_version": 1,
            "time_reference": "wav_seconds",
            "contexts": [
                {"timestamp_seconds": timestamp, "context": contexts[timestamp]}
                for timestamp in sorted(contexts)
            ],
        }
        _atomic_json(destination / "contexts.json", context_document)
        event_document = {
            "schema_version": 1,
            "time_reference": "wav_seconds",
            "annotations": [annotations[timestamp] for timestamp in sorted(annotations)],
        }
        _atomic_json(destination / "events.json", event_document)
        _atomic_json(destination / "metadata.json", {
            "SessionId": session_id,
            "MachineId": metadata.get("machine_id"),
            "SourceRecording": {"Folder": session_id, "StartSeconds": 0.0},
            "sample_rate_hz": SAMPLE_RATE_HZ,
            "channels": CHANNELS,
            "duration_seconds": frame_count / SAMPLE_RATE_HZ,
        })
        manifest = {
            "session_id": session_id,
            "source_session_dir": str(session_dir),
            "recording_dir": str(destination),
            "audio_windows": len(windows),
            "audio_frames": frame_count,
            "duration_seconds": frame_count / SAMPLE_RATE_HZ,
            "context_snapshots": len(contexts),
            "quality_annotations": len(annotations),
            "invalid_quality_annotations": invalid_quality,
            "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        _atomic_json(destination / "export.manifest.json", manifest)
        return manifest


class TrainingCoordinator:
    """Single-worker, non-blocking coordinator for training after ``stop``."""

    def __init__(
        self,
        *,
        data_root: Path,
        project_root: Path = PROJECT_ROOT,
        split: str = "train",
        epochs: int = 1,
        device: str = "cpu",
        threads: int = 1,
        with_context: bool = True,
        predict_overrides: bool = False,
        min_labeled_windows: int = 120,
        auto_train: bool = True,
        auto_promote: bool = True,
        status_callback: Callable[[str, dict[str, Any]], None] | None = None,
        checkpoint_callback: Callable[[Path], None] | None = None,
        logger: Callable[[str], None] | None = None,
    ) -> None:
        if split not in VALID_SPLITS - {"exclude"}:
            raise ValueError("training split must be train, val, or test")
        if epochs < 1 or threads < 1 or min_labeled_windows < 1:
            raise ValueError("epochs, threads, and min_labeled_windows must be positive")
        self.data_root = Path(data_root).expanduser().resolve()
        self.project_root = Path(project_root).expanduser().resolve()
        self.split = split
        self.epochs = epochs
        self.device = device
        self.threads = threads
        self.predict_overrides = bool(predict_overrides)
        self.with_context = bool(with_context) or self.predict_overrides
        self.min_labeled_windows = min_labeled_windows
        self.auto_train = auto_train
        self.auto_promote = auto_promote
        self.status_callback = status_callback
        self.checkpoint_callback = checkpoint_callback
        self.logger = logger or (lambda _message: None)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="socket-training")
        self._lock = threading.RLock()
        self._jobs: dict[str, str] = {}
        self._futures: dict[str, Future[Any]] = {}

    def close(self, wait: bool = False) -> None:
        self._executor.shutdown(wait=wait, cancel_futures=not wait)

    def enqueue(self, session_id: str, session_dir: Path, ai_mode: int) -> dict[str, Any]:
        if ai_mode != 1:
            return {"state": "not_learning_mode", "trainingState": "not_applicable"}
        with self._lock:
            previous = self._jobs.get(session_id)
            if previous is not None:
                return {"state": "trainingQueued", "trainingState": previous}
            self._jobs[session_id] = "queued"
        self._status(session_id, "queued", "Session queued for recorded-quality export")
        future = self._executor.submit(self._run, session_id, Path(session_dir).resolve())
        with self._lock:
            self._futures[session_id] = future
        future.add_done_callback(lambda completed: self._future_finished(session_id, completed))
        return {"state": "trainingQueued", "trainingState": "queued"}

    def _future_finished(self, session_id: str, future: Future[Any]) -> None:
        """Never leave a persisted job in ``preparing`` after an uncaught error."""
        with self._lock:
            self._futures.pop(session_id, None)
        try:
            future.result()
        except Exception as exc:
            self.logger(f"Training coordinator unexpected failure {session_id}: {type(exc).__name__}: {exc}")
            self._status(session_id, "failed", str(exc))

    def _status(self, session_id: str, state: str, message: str, **extra: Any) -> None:
        with self._lock:
            self._jobs[session_id] = state
        if self.status_callback is not None:
            self.status_callback(session_id, {"training_state": state, "training_message": message, **extra})

    def _ensure_split(self, session_id: str) -> Path:
        path = self.data_root / "source_splits.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        rows: list[dict[str, str]] = []
        if path.is_file():
            with path.open(encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                if set(SPLIT_FIELDS) - set(reader.fieldnames or ()):
                    raise ValueError("source_splits.csv has an invalid header")
                rows = [{field: (entry.get(field) or "").strip() for field in SPLIT_FIELDS} for entry in reader]
        existing = {row["recording_id"]: row for row in rows if row.get("recording_id")}
        row = existing.get(session_id)
        if row is None:
            # A fresh deployment has no split table yet.  Seed one source in
            # each required split automatically.  After that, use the new
            # recording's labels to fill missing classes in validation/test;
            # recordings that do not improve evaluation coverage stay in train.
            # Existing rows are immutable so retries/recovery never move a
            # source between sets.
            split = self.split
            if self.split == "train":
                split = self._automatic_split_for_recording(rows, session_id)
            rows.append({"recording_id": session_id, "source_recording_id": session_id, "split": split})
        lines: list[str] = []
        output = tempfile.SpooledTemporaryFile(mode="w+", encoding="utf-8", newline="")
        try:
            writer = csv.DictWriter(output, fieldnames=SPLIT_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
            output.seek(0)
            lines = output.readlines()
        finally:
            output.close()
        _atomic_lines(path, lines)
        return path

    def _recording_scores(self, recording_id: str) -> set[int]:
        """Read recorded quality scores exported for one source recording."""
        events_path = self.data_root / "raw" / recording_id / "events.json"
        try:
            payload = json.loads(events_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return set()
        annotations = payload.get("annotations") if isinstance(payload, dict) else None
        if not isinstance(annotations, list):
            return set()
        scores: set[int] = set()
        for annotation in annotations:
            if not isinstance(annotation, dict):
                continue
            try:
                score = int(annotation.get("quality"))
            except (TypeError, ValueError):
                continue
            if score in RECORDED_MODEL_SCORES:
                scores.add(score)
        return scores

    def _automatic_split_for_recording(self, rows: list[dict[str, str]], session_id: str) -> str:
        """Choose a split that improves class coverage without source leakage."""
        covered = {split: set() for split in ("train", "val", "test")}
        for row in rows:
            split = row.get("split")
            if split in covered:
                covered[split].update(self._recording_scores(row["recording_id"]))

        # Keep the first source in train.  If exported labels are unavailable
        # (for example during recovery of an old artifact), retain the simple
        # train/val/test bootstrap behavior rather than guessing.
        if not rows:
            return "train"
        scores = self._recording_scores(session_id)
        if not scores:
            present = {row.get("split") for row in rows}
            for candidate in ("val", "test"):
                if candidate not in present:
                    return candidate
            return "train"

        gains = {
            candidate: len(scores - covered[candidate])
            for candidate in ("val", "test")
        }
        best_split = max(gains, key=lambda candidate: (gains[candidate], candidate == "val"))
        return best_split if gains[best_split] else "train"

    def _run_training_process(self, session_id: str, command: list[str], log_path: Path) -> int:
        """Stream child-training output to both the persisted log and Docker stdout."""
        process = subprocess.Popen(
            command,
            cwd=self.project_root,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        output: Queue[str | None] = Queue()

        def read_output() -> None:
            assert process.stdout is not None
            try:
                for line in process.stdout:
                    output.put(line)
            finally:
                output.put(None)

        reader = threading.Thread(target=read_output, name=f"training-output-{session_id}", daemon=True)
        reader.start()
        deadline = time.monotonic() + 24 * 60 * 60
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as log:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    process.kill()
                    raise subprocess.TimeoutExpired(command, 24 * 60 * 60)
                try:
                    line = output.get(timeout=min(1.0, remaining))
                except Empty:
                    continue
                if line is None:
                    break
                log.write(line)
                log.flush()
                message = line.rstrip()
                if message:
                    self.logger(f"[TRAINING_OUTPUT] sessionId={session_id} {message}")
        returncode = process.wait(timeout=30)
        reader.join(timeout=30)
        return returncode

    @staticmethod
    def _split_coverage(path: Path) -> dict[str, int]:
        coverage = {"train": 0, "val": 0, "test": 0}
        if not path.is_file():
            return coverage
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("split") in coverage:
                    coverage[row["split"]] += 1
        return coverage

    def _dataset_fingerprint(self, split_csv: Path) -> str:
        """Fingerprint immutable exported inputs used to build the dataset cache."""
        digest = hashlib.sha256()
        digest.update(split_csv.read_bytes())
        raw_root = self.data_root / "raw"
        for manifest in sorted(raw_root.glob("*/export.manifest.json")):
            digest.update(str(manifest.relative_to(raw_root)).encode("utf-8"))
            digest.update(manifest.read_bytes())
        return digest.hexdigest()

    def _prepare_dataset(self, split_csv: Path, session_id: str) -> tuple[Path, str, bool]:
        """Build once per input snapshot and reuse the immutable result."""
        fingerprint = self._dataset_fingerprint(split_csv)
        cache_root = self.data_root / "prepared_datasets" / fingerprint
        prepared = cache_root / "segments_5s"
        marker = cache_root / "dataset.fingerprint.json"
        if marker.is_file() and (prepared / "segments.csv").is_file():
            self._status(session_id, "preparing", "Reusing immutable five-second dataset",
                         prepared_dir=str(prepared), dataset_fingerprint=fingerprint, dataset_reused=True)
            return prepared, fingerprint, True
        if cache_root.exists():
            # This directory is owned by this generated cache namespace. A
            # partial build from a killed worker must not be reused.
            shutil.rmtree(cache_root)
        cache_root.mkdir(parents=True, exist_ok=True)
        self._status(session_id, "preparing", "Building immutable five-second dataset",
                     dataset_fingerprint=fingerprint, dataset_reused=False)
        build_dataset_segments(self.data_root / "raw", split_csv, prepared)
        marker.write_text(json.dumps({
            "fingerprint": fingerprint,
            "split_csv": str(split_csv),
            "createdAtUtc": datetime.now(timezone.utc).isoformat(),
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return prepared, fingerprint, False

    def _run(self, session_id: str, session_dir: Path) -> None:
        job_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{session_id[:8]}"
        job_root = self.data_root / "jobs" / job_id
        try:
            self._status(session_id, "exporting", "Exporting socket audio and annotations")
            manifest = SocketSessionExporter().export(session_dir, self.data_root / "raw")
            split_csv = self._ensure_split(session_id)
            if not self.auto_train:
                self._status(session_id, "captured", "Session exported; automatic training is disabled",
                             manifest=manifest, split_csv=str(split_csv))
                return
            coverage = self._split_coverage(split_csv)
            if any(value == 0 for value in coverage.values()):
                self._status(session_id, "waiting_for_dataset",
                             "Add at least one source recording to train, val, and test in source_splits.csv",
                             manifest=manifest, split_coverage=coverage, split_csv=str(split_csv))
                return
            prepared, dataset_fingerprint, dataset_reused = self._prepare_dataset(split_csv, session_id)
            try:
                names, rows = load_recorded_quality(
                    data_dir=prepared,
                    csv_path=prepared / "segments.csv",
                    required_scores=RECORDED_MODEL_SCORES,
                )
            except ValueError as exc:
                message = str(exc)
                if "requires every configured grade in train" not in message:
                    raise
                self._status(
                    session_id,
                    "waiting_for_dataset",
                    message,
                    prepared_dir=str(prepared),
                    expected_class_names=list(EXPECTED_RECORDED_CLASS_NAMES),
                    dataset_fingerprint=dataset_fingerprint,
                    dataset_reused=dataset_reused,
                )
                self.logger(f"{session_id}: waiting for complete class coverage: {message}")
                return
            coverage_blockers, split_label_counts = _evaluation_coverage_blockers(rows, names)
            if coverage_blockers:
                message = "Training waiting for complete validation/test class coverage: " + "; ".join(
                    coverage_blockers
                )
                self._status(
                    session_id,
                    "waiting_for_dataset",
                    message,
                    prepared_dir=str(prepared),
                    class_names=names,
                    split_label_counts=split_label_counts,
                    expected_class_names=list(EXPECTED_RECORDED_CLASS_NAMES),
                    dataset_fingerprint=dataset_fingerprint,
                    dataset_reused=dataset_reused,
                )
                self.logger(f"{session_id}: {message}; counts={split_label_counts}")
                return
            if len([row for row in rows if row["split"] == "train"]) < self.min_labeled_windows:
                self._status(session_id, "waiting_for_dataset",
                             f"Need at least {self.min_labeled_windows} eligible labelled train windows",
                             prepared_dir=str(prepared), class_names=names, eligible_windows=len(rows),
                             dataset_fingerprint=dataset_fingerprint, dataset_reused=dataset_reused)
                return
            self._status(session_id, "training", "Running CNN1D-VAE training", prepared_dir=str(prepared),
                         dataset_fingerprint=dataset_fingerprint, dataset_reused=dataset_reused)
            output_root = job_root / "training_runs"
            command = [sys.executable, str(self.project_root / "main.py"),
                       "--mode", "train", "--task", "classification", "--model", "cnn",
                       "--device", self.device, "--epochs", str(self.epochs),
                       "--threads", str(self.threads), "--quality-target", "recorded",
                       "--predict-overrides" if self.predict_overrides else "--no-predict-overrides",
                       "--data-dir", str(prepared), "--csv", str(prepared / "segments.csv"),
                       "--output-dir", str(output_root)]
            if self.with_context:
                command.extend(["--with-context", "--context-data-dir", str(self.data_root / "raw")])
            log_path = job_root / "training.log"
            returncode = self._run_training_process(session_id, command, log_path)
            if returncode != 0:
                raise RuntimeError(f"training process exited with code {returncode}")
            metrics = sorted(output_root.glob("**/classification/cnn/metrics.json"), key=lambda path: path.stat().st_mtime)
            checkpoint = metrics[-1].with_name("best.pt") if metrics else None
            if checkpoint is None or not checkpoint.is_file():
                raise RuntimeError("training completed without metrics.json and best.pt")
            self._status(session_id, "completed", "Training completed", prepared_dir=str(prepared),
                         metrics_file=str(metrics[-1]), checkpoint_file=str(checkpoint), training_log=str(log_path),
                         dataset_fingerprint=dataset_fingerprint, dataset_reused=dataset_reused)
            if self.auto_promote and self.checkpoint_callback is not None:
                blockers = _promotion_blockers(metrics[-1])
                if blockers:
                    message = "Training completed; checkpoint promotion blocked"
                    self.logger(f"{session_id}: {message}: {'; '.join(blockers)}")
                    self._status(session_id, "completed", message, prepared_dir=str(prepared),
                                 metrics_file=str(metrics[-1]), checkpoint_file=str(checkpoint),
                                 training_log=str(log_path), promotion_blocked=True,
                                 promotion_blockers=blockers)
                    return
                self.checkpoint_callback(checkpoint)
                self._status(session_id, "promoted", "Training completed and checkpoint promoted",
                             prepared_dir=str(prepared), metrics_file=str(metrics[-1]),
                             checkpoint_file=str(checkpoint), training_log=str(log_path),
                             dataset_fingerprint=dataset_fingerprint, dataset_reused=dataset_reused)
        except Exception as exc:
            self.logger(f"Training coordinator session {session_id} failed: {type(exc).__name__}: {exc}")
            self._status(session_id, "failed", str(exc), job_dir=str(job_root))


__all__ = ["SocketSessionExporter", "TrainingCoordinator"]
