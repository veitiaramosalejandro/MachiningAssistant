"""Preflight for independent quality-3 sessions required by task 08.

The audit is intentionally read-only. It inspects recording-level assignments,
PCM headers, quality annotations, activity annotations and the context fields
that the RTSP contract requires. It never moves recordings, creates labels or
derives adjusted CNC values from actual values.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import wave
from typing import Any, Mapping


SAMPLE_RATE = 44100
CHANNELS = 2
SAMPLE_WIDTH = 2
TARGET_SPLITS = ("val", "test")
TARGET_QUALITY = 3


def _read_json(path: Path) -> Mapping[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, Mapping):
        raise ValueError(f"{path}: expected a JSON object")
    return value


def _read_split_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"recording_id", "source_recording_id", "split"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"{path}: missing recording split columns")
    return [
        {key: (row.get(key) or "").strip() for key in required}
        for row in rows
        if any((row.get(key) or "").strip() for key in required)
    ]


def _quality_values(annotations: list[Mapping[str, Any]]) -> list[int | float]:
    values = []
    for annotation in annotations:
        value = annotation.get("quality")
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            values.append(value)
    return values


def _activity_status(annotations: list[Mapping[str, Any]]) -> dict[str, Any]:
    direct_values = []
    legacy_values = []
    for annotation in annotations:
        direct = annotation.get("machineActivity", annotation.get("machine_activity"))
        if direct is not None:
            direct_values.append(direct)
        legacy = annotation.get("machine_state")
        if legacy is not None:
            legacy_values.append(legacy)

    direct_ready = bool(direct_values) and all(value == 3 for value in direct_values)
    legacy_ready = bool(legacy_values) and all(value == "machining" for value in legacy_values)
    if direct_ready:
        status = "direct_machine_activity_3"
        ready = True
    elif legacy_ready:
        status = "legacy_machine_state_machining"
        ready = True
    else:
        status = "missing_or_inconsistent_machine_activity"
        ready = False
    return {
        "status": status,
        "ready": ready,
        "direct_values": direct_values,
        "legacy_values": legacy_values,
    }


def _context_status(context_rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    direct_count = 0
    legacy_count = 0
    missing_adjusted = 0
    missing_tool_diameter = 0
    for row in context_rows:
        context = row.get("context")
        if not isinstance(context, Mapping):
            continue
        if "schemaVersion" in context:
            direct_count += 1
            adjusted_spindle = context.get("adjustedSpindleRpm")
            adjusted_feed = context.get("adjustedFeedMmPerMin")
            diameter = context.get("toolDiameterMm")
        else:
            legacy_count += 1
            parameters = context.get("Parameters")
            parameters = parameters if isinstance(parameters, Mapping) else {}
            spindle = parameters.get("SpindleSpeed")
            spindle = spindle if isinstance(spindle, Mapping) else {}
            feed = parameters.get("FeedRate")
            feed = feed if isinstance(feed, Mapping) else {}
            tool = context.get("Tool")
            tool = tool if isinstance(tool, Mapping) else {}
            adjusted_spindle = spindle.get("AdjustedRpm")
            adjusted_feed = feed.get("AdjustedMmPerMin")
            diameter = tool.get("DiameterMm")
        if adjusted_spindle is None or adjusted_feed is None:
            missing_adjusted += 1
        if diameter is None:
            missing_tool_diameter += 1
    return {
        "snapshot_count": len(context_rows),
        "direct_dto_snapshots": direct_count,
        "legacy_snapshots": legacy_count,
        "snapshots_missing_adjusted_features": missing_adjusted,
        "snapshots_missing_tool_diameter": missing_tool_diameter,
        "ready_for_rtsp_context_features": bool(context_rows)
        and missing_adjusted == 0
        and missing_tool_diameter == 0,
    }


def _audio_status(path: Path) -> dict[str, Any]:
    try:
        with wave.open(str(path), "rb") as audio:
            values = {
                "sample_rate_hz": audio.getframerate(),
                "channels": audio.getnchannels(),
                "sample_width_bytes": audio.getsampwidth(),
                "compression": audio.getcomptype(),
                "frame_count": audio.getnframes(),
            }
    except (OSError, EOFError, wave.Error) as exc:
        return {"ready": False, "error": str(exc)}
    values["ready"] = (
        values["sample_rate_hz"] == SAMPLE_RATE
        and values["channels"] == CHANNELS
        and values["sample_width_bytes"] == SAMPLE_WIDTH
        and values["compression"] == "NONE"
        and values["frame_count"] >= SAMPLE_RATE * 5
    )
    return values


def _session_report(raw_dir: Path, row: Mapping[str, str]) -> dict[str, Any]:
    recording_id = row["recording_id"]
    folder = raw_dir / recording_id
    metadata = _read_json(folder / "metadata.json")
    events_document = _read_json(folder / "events.json")
    contexts_document = _read_json(folder / "contexts.json")
    annotations = [
        value for value in events_document.get("annotations", [])
        if isinstance(value, Mapping)
    ]
    context_rows = [
        value for value in contexts_document.get("contexts", [])
        if isinstance(value, Mapping)
    ]
    quality_values = _quality_values(annotations)
    quality_counts = {str(key): count for key, count in sorted(Counter(quality_values).items(), key=lambda item: item[0])}
    target_only = bool(quality_values) and set(quality_values) == {TARGET_QUALITY}
    activity = _activity_status(annotations)
    context = _context_status(context_rows)
    audio = _audio_status(folder / "audio_000000.wav")
    return {
        "recording_id": recording_id,
        "source_recording_id": row["source_recording_id"],
        "split": row["split"],
        "duration_seconds": metadata.get("duration_seconds"),
        "annotation_count": len(annotations),
        "quality_counts": quality_counts,
        "target_quality_only": target_only,
        "target_quality_annotation_count": quality_values.count(TARGET_QUALITY),
        "activity": activity,
        "context": context,
        "audio": audio,
    }


def audit_task08(
    raw_dir: str | Path,
    split_csv: str | Path,
    *,
    target_quality: int = TARGET_QUALITY,
    require_context: bool = True,
) -> dict[str, Any]:
    """Audit whether task 08 has independent target sessions for val/test."""
    if target_quality != TARGET_QUALITY:
        raise ValueError("task 08 currently defines quality 3 as its target")
    raw_path = Path(raw_dir).expanduser().resolve()
    split_path = Path(split_csv).expanduser().resolve()
    rows = _read_split_rows(split_path)
    sessions = [_session_report(raw_path, row) for row in rows if row["split"] != "exclude"]

    pure_target_by_split = {
        split: [
            session["recording_id"]
            for session in sessions
            if session["split"] == split and session["target_quality_only"]
        ]
        for split in ("train", "val", "test")
    }
    blockers: list[dict[str, Any]] = []
    for split in TARGET_SPLITS:
        if not pure_target_by_split[split]:
            blockers.append({
                "code": "missing_independent_target_session",
                "split": split,
                "message": "No complete quality-3 session is assigned to this split.",
            })

    invalid_audio = [
        session["recording_id"]
        for session in sessions
        if not session["audio"].get("ready", False)
    ]
    if invalid_audio:
        blockers.append({"code": "invalid_audio", "recording_ids": invalid_audio})

    if require_context:
        invalid_context = [
            session["recording_id"]
            for session in sessions
            if not session["context"]["ready_for_rtsp_context_features"]
        ]
        if invalid_context:
            blockers.append({
                "code": "context_features_incomplete",
                "recording_ids": invalid_context,
                "message": "Adjusted spindle/feed and tool diameter must be received; no values are inferred.",
            })

    source_splits: dict[str, set[str]] = {}
    for session in sessions:
        source_splits.setdefault(session["source_recording_id"], set()).add(session["split"])
    leakage = {
        source: sorted(splits)
        for source, splits in source_splits.items()
        if len(splits) > 1
    }
    if leakage:
        blockers.append({"code": "source_split_leakage", "sources": leakage})

    return {
        "schema_version": 1,
        "task": "08",
        "target_quality": target_quality,
        "required_splits": list(TARGET_SPLITS),
        "require_context": require_context,
        "pure_target_sessions_by_split": pure_target_by_split,
        "source_split_leakage": leakage,
        "sessions": sessions,
        "blockers": blockers,
        "ready_for_task08": not blockers,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--split-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--audio-only", action="store_true", help="Do not block on missing RTSP CNC features")
    args = parser.parse_args(argv)
    report = audit_task08(args.raw_dir, args.split_csv, require_context=not args.audio_only)
    serialized = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output is not None:
        output = args.output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(serialized, encoding="utf-8")
    print(serialized, end="")
    return 0 if report["ready_for_task08"] else 2


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["audit_task08", "main"]
