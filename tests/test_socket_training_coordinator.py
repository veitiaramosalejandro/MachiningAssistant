import json
import csv
import threading
import time

from Integration.socket_training_bridge import WINDOW_BYTES, SocketTrainingBridge
from Integration.socket_training_coordinator import (
    EXPECTED_RECORDED_CLASS_NAMES,
    SocketSessionExporter,
    TrainingCoordinator,
    _canonical_context,
    _evaluation_coverage_blockers,
    _promotion_blockers,
)


SESSION_ID = "68cdc893-6213-49bd-b15a-8dfb5961437e"


def _start(ai_mode):
    return {
        "sessionId": SESSION_ID,
        "url": "rtsp://127.0.0.1:8555/audio",
        "origin": "Driver",
        "aiMode": ai_mode,
    }


def _context():
    return {
        "machineState": "machining",
        "Operation": "milling",
        "Strategy": "roughing",
        "PartMaterial": "steel",
        "Tool": {"Type": "end mill", "DiameterMm": 12.5, "Flutes": 4},
        "Parameters": {
            "SpindleSpeed": {"AdjustmentPercent": 100},
            "FeedRate": {"AdjustmentPercent": 98},
        },
        "qualityClassification": "GOOD",
    }


def test_ai_mode_two_publishes_result_callback(tmp_path):
    results = []

    class Predictor:
        sample_rate = 44100
        valid_frames = 44100 * 5
        model_family = "CNN1D-VAE"
        class_names = ["good"]
        context_schema = None

        def predict_pcm(self, pcm, *, sample_rate, context=None):
            return {
                "predicted_class_index": 0,
                "predicted_label": "good",
                "quality_classification": 5,
                "spindle_override_percent": 79.0,
                "feed_override_percent": 73.0,
                "confidence": 0.9,
                "class_probabilities": {"good": 0.9},
                "start_s": 0.0,
                "end_s": 5.0,
            }

    bridge = SocketTrainingBridge(tmp_path, lambda _message: None, predictor=Predictor(), result_callback=results.append)
    bridge.on_start(_start(2))
    bridge.on_audio({"sessionId": SESSION_ID, "pcm16le": b"\x00" * WINDOW_BYTES})
    bridge.wait_for_response_idle(SESSION_ID)

    assert results[0]["sessionId"] == SESSION_ID
    assert results[0]["predictedLabel"] == "good"
    assert results[0]["qualityClassification"] == 5
    assert results[0]["spindleOverridePercent"] == 79.0
    assert results[0]["feedOverridePercent"] == 73.0
    assert bridge.status(SESSION_ID)["learning_session"] is False
    bridge.close(wait=True)


def test_ai_mode_two_reception_is_not_blocked_by_response_worker(tmp_path):
    worker_started = threading.Event()
    release_worker = threading.Event()

    class SlowPredictor:
        sample_rate = 44100
        valid_frames = 44100 * 5
        model_family = "CNN1D-VAE"
        class_names = ["good"]
        context_schema = None

        def predict_pcm(self, pcm, *, sample_rate, context=None):
            worker_started.set()
            release_worker.wait(timeout=5)
            return {
                "predicted_class_index": 0,
                "predicted_label": "good",
                "confidence": 0.9,
                "class_probabilities": {"good": 0.9},
                "start_s": 0.0,
                "end_s": 5.0,
            }

    bridge = SocketTrainingBridge(tmp_path, lambda _message: None, predictor=SlowPredictor())
    bridge.on_start(_start(2))
    started_at = time.perf_counter()
    bridge.on_audio({"sessionId": SESSION_ID, "pcm16le": b"\x00" * WINDOW_BYTES})
    reception_elapsed = time.perf_counter() - started_at

    try:
        assert reception_elapsed < 1.0
        assert worker_started.wait(timeout=1.0)
    finally:
        release_worker.set()
        bridge.wait_for_response_idle(SESSION_ID)
        bridge.close(wait=True)


def test_exporter_creates_recorded_quality_layout_without_inventing_labels(tmp_path):
    bridge = SocketTrainingBridge(tmp_path / "sessions", lambda _message: None)
    bridge.on_start(_start(1))
    bridge.on_data({
        "sessionId": SESSION_ID,
        "sequence": 1,
        "kind": "context",
        "data": _context(),
        "positionSeconds": 0,
        "aiMode": 1,
    })
    bridge.on_audio({"sessionId": SESSION_ID, "pcm16le": b"\x00" * WINDOW_BYTES})

    manifest = SocketSessionExporter().export(
        tmp_path / "sessions" / SESSION_ID,
        tmp_path / "raw",
    )
    recording = tmp_path / "raw" / SESSION_ID
    events = json.loads((recording / "events.json").read_text(encoding="utf-8"))
    contexts = json.loads((recording / "contexts.json").read_text(encoding="utf-8"))
    assert manifest["audio_windows"] == 1
    assert events["annotations"][0]["quality"] == 4
    assert events["annotations"][0]["machine_state"] == "machining"
    assert contexts["contexts"][0]["context"]["Tool"]["DiameterMm"] == 12.5
    assert "qualityClassification" not in contexts["contexts"][0]["context"]


def test_clean_training_root_bootstraps_required_source_splits(tmp_path):
    coordinator = TrainingCoordinator(data_root=tmp_path, auto_train=False)
    try:
        for session_id in ("recording-train", "recording-val", "recording-test", "recording-next"):
            coordinator._ensure_split(session_id)

        with (tmp_path / "source_splits.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))

        assert [row["split"] for row in rows] == ["train", "val", "test", "train"]

        # Reprocessing an existing session keeps its original assignment.
        coordinator._ensure_split("recording-val")
        with (tmp_path / "source_splits.csv").open(newline="", encoding="utf-8") as handle:
            rows_after_retry = list(csv.DictReader(handle))
        assert rows_after_retry == rows
    finally:
        coordinator.close(wait=True)


def test_clean_training_root_uses_new_labels_to_fill_eval_splits(tmp_path):
    coordinator = TrainingCoordinator(data_root=tmp_path, auto_train=False)

    def export_labels(session_id, scores):
        recording_dir = tmp_path / "raw" / session_id
        recording_dir.mkdir(parents=True)
        (recording_dir / "events.json").write_text(
            json.dumps({"annotations": [{"quality": score} for score in scores]}),
            encoding="utf-8",
        )

    try:
        export_labels("recording-train", [3])
        export_labels("recording-val", range(1, 8))
        export_labels("recording-test", range(1, 8))
        export_labels("recording-next", range(1, 8))
        for session_id in ("recording-train", "recording-val", "recording-test", "recording-next"):
            coordinator._ensure_split(session_id)

        with (tmp_path / "source_splits.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert [row["split"] for row in rows] == ["train", "val", "test", "train"]
    finally:
        coordinator.close(wait=True)


def test_evaluation_preflight_rejects_splits_without_all_recorded_classes():
    class_names = list(EXPECTED_RECORDED_CLASS_NAMES)
    rows = [
        {"split": "train", "label_index": index}
        for index in range(len(class_names))
    ]
    rows.extend({"split": "val", "label_index": 2} for _ in range(3))
    rows.extend({"split": "test", "label_index": 4} for _ in range(3))

    blockers, counts = _evaluation_coverage_blockers(rows, class_names)

    assert blockers
    assert "val is missing recorded quality classes" in blockers[0]
    assert "test is missing recorded quality classes" in blockers[1]
    assert counts["val"] == [0, 0, 3, 0, 0, 0, 0]
    assert counts["test"] == [0, 0, 0, 0, 3, 0, 0]


def test_evaluation_preflight_accepts_all_recorded_classes():
    class_names = list(EXPECTED_RECORDED_CLASS_NAMES)
    rows = [
        {"split": split, "label_index": index}
        for split in ("train", "val", "test")
        for index in range(len(class_names))
    ]

    blockers, counts = _evaluation_coverage_blockers(rows, class_names)

    assert blockers == []
    assert counts["val"] == [1] * len(class_names)
    assert counts["test"] == [1] * len(class_names)


def test_exporter_uses_numeric_machining_activity_from_socket_contract(tmp_path):
    bridge = SocketTrainingBridge(tmp_path / "sessions", lambda _message: None)
    bridge.on_start(_start(1))
    bridge.on_data({
        "sessionId": SESSION_ID,
        "sequence": 1,
        "kind": "context",
        "data": {
            "machineState": 2,
            "machineActivity": 3,
            "qualityClassification": 4,
        },
        "positionSeconds": 0,
        "aiMode": 1,
    })
    bridge.on_audio({"sessionId": SESSION_ID, "pcm16le": b"\x00" * WINDOW_BYTES})

    SocketSessionExporter().export(
        tmp_path / "sessions" / SESSION_ID,
        tmp_path / "raw",
    )
    events = json.loads(
        (tmp_path / "raw" / SESSION_ID / "events.json").read_text(encoding="utf-8")
    )
    assert events["annotations"][0]["machine_state"] == "machining"


def test_exporter_does_not_replace_machining_with_same_position_idle(tmp_path):
    bridge = SocketTrainingBridge(tmp_path / "sessions", lambda _message: None)
    bridge.on_start(_start(1))
    for sequence, activity in ((1, 3), (2, 1)):
        bridge.on_data({
            "sessionId": SESSION_ID,
            "sequence": sequence,
            "kind": "context",
            "data": {
                "machineState": 2 if activity == 3 else 1,
                "machineActivity": activity,
                "qualityClassification": 4,
            },
            "positionSeconds": 0,
            "aiMode": 1,
        })
    bridge.on_audio({"sessionId": SESSION_ID, "pcm16le": b"\x00" * WINDOW_BYTES})

    SocketSessionExporter().export(
        tmp_path / "sessions" / SESSION_ID,
        tmp_path / "raw",
    )
    events = json.loads(
        (tmp_path / "raw" / SESSION_ID / "events.json").read_text(encoding="utf-8")
    )
    assert events["annotations"][0]["machine_state"] == "machining"


def test_exporter_prefers_window_aligned_training_labels(tmp_path):
    bridge = SocketTrainingBridge(tmp_path / "sessions", lambda _message: None)
    bridge.on_start(_start(1))
    bridge.on_audio({"sessionId": SESSION_ID, "pcm16le": b"\x00" * WINDOW_BYTES})
    aligned = {
        "window_start_seconds": 0.0,
        "window_end_seconds": 5.0,
        "training_eligible": True,
        "quality_score": 3,
        "source_context": {
            "machineState": 2,
            "machineActivity": 3,
            "qualityClassification": 3,
            "operation": "Finishing",
        },
    }
    (tmp_path / "sessions" / SESSION_ID / "aligned_training.jsonl").write_text(
        json.dumps(aligned) + "\n", encoding="utf-8"
    )

    SocketSessionExporter().export(
        tmp_path / "sessions" / SESSION_ID,
        tmp_path / "raw",
    )
    recording = tmp_path / "raw" / SESSION_ID
    events = json.loads((recording / "events.json").read_text(encoding="utf-8"))
    contexts = json.loads((recording / "contexts.json").read_text(encoding="utf-8"))
    assert events["annotations"] == [{
        "timestamp_seconds": 0.0,
        "machine_state": "machining",
        "quality": 3,
        "quality_classification": "COMPLIANT",
    }]
    assert contexts["contexts"][0]["context"]["Operation"] == "Finishing"


def test_exporter_maps_machining_context_dto_fields_without_deriving_values(tmp_path):
    bridge = SocketTrainingBridge(tmp_path / "sessions", lambda _message: None)
    bridge.on_start(_start(1))
    bridge.on_data({
        "sessionId": SESSION_ID,
        "sequence": 1,
        "kind": "context",
        "data": {
            "schemaVersion": 6,
            "contextId": "context-1",
            "machineId": "machine-1",
            "driverSessionId": "driver-1",
            "sequence": 1,
            "occurredAtUtc": "2026-12-10T10:12:43Z",
            "partMaterial": 30,
            "partMaterialDesignation": "EN AW-6082",
            "operation": "Finishing",
            "strategy": 3,
            "toolType": 1,
            "toolTypeDesignation": "End mill",
            "toolMaterial": 20,
            "toolMaterialDesignation": "Cemented carbide",
            "toolDiameterMm": 16,
            "toolTeethCount": 3,
            "programmedSpindleRpm": 2000,
            "spindleOverridePercent": 100,
            "adjustedSpindleRpm": 1998,
            "programmedFeedMmPerMin": 1100,
            "feedOverridePercent": 100,
            "adjustedFeedMmPerMin": 1098,
            "actualSpindleRpm": 1998,
            "actualFeedMmPerMin": 1098,
            "machineState": 2,
            "machineActivity": 3,
            "qualityClassification": 4,
        },
        "positionSeconds": 0,
        "aiMode": 1,
    })
    bridge.on_audio({"sessionId": SESSION_ID, "pcm16le": b"\x00" * WINDOW_BYTES})

    SocketSessionExporter().export(
        tmp_path / "sessions" / SESSION_ID,
        tmp_path / "raw",
    )
    contexts = json.loads(
        (tmp_path / "raw" / SESSION_ID / "contexts.json").read_text(encoding="utf-8")
    )
    context = contexts["contexts"][0]["context"]
    assert context["Strategy"] == "Finishing"
    assert context["PartMaterial"] == "EN AW-6082"
    assert context["Tool"]["Material"] == "Cemented carbide"
    assert context["Parameters"]["SpindleSpeed"]["AdjustedRpm"] == 1998
    assert context["Parameters"]["FeedRate"]["AdjustedMmPerMin"] == 1098


def test_canonical_context_maps_numeric_material_enums_when_designation_is_missing():
    context = _canonical_context({
        "partMaterial": 30,
        "toolMaterial": 20,
        "toolType": 1,
        "strategy": 3,
    })

    assert context["PartMaterial"] == "Aluminium"
    assert context["Tool"]["Material"] == "CementedCarbide"
    assert context["Tool"]["Type"] == "EndMill"
    assert context["Strategy"] == "Finishing"


def test_promotion_gate_allows_diagnostic_models_with_incomplete_evaluation_support(tmp_path):
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps({
        "class_names": list(EXPECTED_RECORDED_CLASS_NAMES),
        "label_counts": {
            "train": [28, 80, 65, 8, 12, 9, 7],
            "val": [36, 0, 27, 0, 4, 0, 0],
            "test": [4, 0, 30, 83, 2, 1, 0],
        },
        "scores_calibrated": False,
        "validated_for_real_machine_faults": False,
    }), encoding="utf-8")

    blockers = _promotion_blockers(metrics)

    assert blockers == []


def test_promotion_gate_allows_complete_metrics_even_when_diagnostic_only(tmp_path):
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps({
        "class_names": list(EXPECTED_RECORDED_CLASS_NAMES),
        "label_counts": {"val": [10, 10, 10, 10, 10, 10, 10], "test": [10, 10, 10, 10, 10, 10, 10]},
        "scores_calibrated": True,
        "validated_for_real_machine_faults": True,
    }), encoding="utf-8")

    assert _promotion_blockers(metrics) == []


def test_promotion_gate_rejects_checkpoint_with_only_five_quality_classes(tmp_path):
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps({
        "class_names": ["1", "2", "3", "4", "5"],
        "label_counts": {"train": [1, 1, 1, 1, 1]},
    }), encoding="utf-8")

    blockers = _promotion_blockers(metrics)

    assert blockers and "exactly the seven recorded quality classes" in blockers[0]


def test_stop_enqueues_export_even_when_automatic_training_is_disabled(tmp_path):
    states = []
    bridge = SocketTrainingBridge(tmp_path / "sessions", lambda _message: None)
    coordinator = TrainingCoordinator(
        data_root=tmp_path / "dataset",
        split="train",
        min_labeled_windows=1,
        auto_train=False,
        status_callback=lambda _session, update: states.append(update["training_state"]),
    )
    bridge.training_coordinator = coordinator
    try:
        bridge.on_start(_start(1))
        bridge.on_data({
            "sessionId": SESSION_ID,
            "sequence": 1,
            "kind": "context",
            "data": _context(),
            "positionSeconds": 0,
            "aiMode": 1,
        })
        bridge.on_audio({"sessionId": SESSION_ID, "pcm16le": b"\x00" * WINDOW_BYTES})
        response = bridge.on_stop({"sessionId": SESSION_ID})
    finally:
        coordinator.close(wait=True)

    assert response["trainingState"] == "queued"
    assert states[-1] == "captured"
    assert (tmp_path / "dataset" / "raw" / SESSION_ID / "audio_000000.wav").is_file()
