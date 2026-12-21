import json

import pytest

from Integration.socket_training_bridge import WINDOW_BYTES, WINDOW_FRAMES, SAMPLE_RATE_HZ, SocketTrainingBridge
from Integration.rtsp_cnc_metadata import build_stream_feature_vector


class _FakeSocketPredictor:
    sample_rate = SAMPLE_RATE_HZ
    valid_frames = WINDOW_FRAMES
    model_family = "CNN1D-VAE"
    class_names = ["good", "bad"]
    context_schema = None
    device = "cpu"

    def predict_pcm(self, pcm, *, sample_rate, context=None):
        assert sample_rate == SAMPLE_RATE_HZ
        assert pcm.shape == (WINDOW_FRAMES, 2)
        return {
            "task": "classification",
            "predicted_class_index": 0,
            "predicted_label": "good",
            "quality_label": "good",
            "confidence": 0.75,
            "class_probabilities": {"good": 0.75, "bad": 0.25},
            "start_s": 0.0,
            "end_s": 5.0,
        }


def test_machining_monitor_context_is_prepared_for_rtsp_training(tmp_path):
    bridge = SocketTrainingBridge(tmp_path, lambda _message: None)
    session_id = "68cdc893-6213-49bd-b15a-8dfb5961437e"
    bridge.on_start({
        "sessionId": session_id,
        "url": "rtsp://127.0.0.1:8555/audio",
        "origin": "RecordingManager",
    })

    context = {
        "Machine": "DMG MORI - DMU 50",
        "Tool": {"DiameterMm": 32.48},
        "Parameters": {
            "SpindleSpeed": {"ProgrammedRpm": 490, "AdjustmentPercent": 100, "AdjustedRpm": 490},
            "FeedRate": {"ProgrammedMmPerMin": 364, "AdjustmentPercent": 98, "AdjustedMmPerMin": 356.72},
        },
    }
    event = {"occurrence": "SpindleAdjusted", "timestamp_seconds": 4.109, "quality": 0}
    bridge.on_data({
        "sessionId": session_id,
        "sequence": 35,
        "kind": "playback",
        "data": {"Context": context, "Events": [event]},
        "positionSeconds": 4.16,
    })
    bridge.on_audio({"sessionId": session_id, "pcm16le": b"\x00" * WINDOW_BYTES})

    aligned = (tmp_path / session_id / "aligned_training.jsonl").read_text(encoding="utf-8").splitlines()
    row = json.loads(aligned[0])
    assert row["events"] == [event]
    assert row["context"]["context"]["context"]["Parameters"]["SpindleSpeed"]["AdjustedRpm"] == 490
    assert build_stream_feature_vector(row["context"]).tolist() == pytest.approx([490.0, 100.0, 490.0, 364.0, 98.0, 356.72, 32.48])


def test_ai_mode_one_pairs_audio_context_and_quality_classification(tmp_path):
    bridge = SocketTrainingBridge(tmp_path, lambda _message: None)
    session_id = "68cdc893-6213-49bd-b15a-8dfb5961437e"
    bridge.on_start({
        "sessionId": session_id,
        "url": "rtsp://127.0.0.1:8555/audio",
        "origin": "Driver",
        "aiMode": 1,
    })
    bridge.on_data({
        "sessionId": session_id,
        "sequence": 1,
        "kind": "context",
        "data": {
            "Machine": "DMG MORI - DMU 50",
            "Tool": {"DiameterMm": 32.48},
            "Parameters": {
                "SpindleSpeed": {"ProgrammedRpm": 490, "AdjustmentPercent": 100, "AdjustedRpm": 490},
                "FeedRate": {"ProgrammedMmPerMin": 364, "AdjustmentPercent": 98, "AdjustedMmPerMin": 356.72},
            },
            "qualityClassification": "EXCELLENT",
        },
        "positionSeconds": 0,
        "aiMode": 1,
    })
    bridge.on_audio({"sessionId": session_id, "pcm16le": b"\x00" * WINDOW_BYTES})

    row = json.loads((tmp_path / session_id / "aligned_training.jsonl").read_text(encoding="utf-8"))
    assert row["learning_session"] is True
    assert row["quality_classification"] == "EXCELLENT"
    assert row["quality_score"] == 5
    assert row["quality_label_index"] == 4
    assert row["training_label_status"] == "eligible"
    assert row["training_eligible"] is True
    assert row["source_context"]["qualityClassification"] == "EXCELLENT"
    assert bridge.status(session_id)["labeled_windows"] == 1


def test_quality_classification_is_not_a_training_label_when_ai_mode_is_not_one(tmp_path):
    bridge = SocketTrainingBridge(tmp_path, lambda _message: None)
    session_id = "68cdc893-6213-49bd-b15a-8dfb5961437e"
    bridge.on_start({
        "sessionId": session_id,
        "url": "rtsp://127.0.0.1:8555/audio",
        "origin": "Driver",
        "aiMode": 2,
    })
    bridge.on_data({
        "sessionId": session_id,
        "sequence": 1,
        "kind": "context",
        "data": {
            "Tool": {"DiameterMm": 32.48},
            "Parameters": {
                "SpindleSpeed": {"ProgrammedRpm": 490, "AdjustmentPercent": 100, "AdjustedRpm": 490},
                "FeedRate": {"ProgrammedMmPerMin": 364, "AdjustmentPercent": 98, "AdjustedMmPerMin": 356.72},
            },
            "qualityClassification": 1,
        },
        "positionSeconds": 0,
        "aiMode": 2,
    })
    bridge.on_audio({"sessionId": session_id, "pcm16le": b"\x00" * WINDOW_BYTES})

    row = json.loads((tmp_path / session_id / "aligned_training.jsonl").read_text(encoding="utf-8"))
    assert row["training_label_status"] == "ai_mode_not_learning"
    assert row["training_eligible"] is False
    assert bridge.status(session_id)["labeled_windows"] == 0


def test_invalid_quality_classification_is_rejected(tmp_path):
    bridge = SocketTrainingBridge(tmp_path, lambda _message: None)
    session_id = "68cdc893-6213-49bd-b15a-8dfb5961437e"
    bridge.on_start({
        "sessionId": session_id,
        "url": "rtsp://127.0.0.1:8555/audio",
        "origin": "Driver",
        "aiMode": 1,
    })
    with pytest.raises(ValueError, match="qualityClassification"):
        bridge.on_data({
            "sessionId": session_id,
            "sequence": 1,
            "kind": "context",
            "data": {"qualityClassification": "UNKNOWN"},
            "positionSeconds": 0,
            "aiMode": 1,
        })


def test_current_direct_camel_case_context_is_prepared_for_rtsp_training(tmp_path):
    bridge = SocketTrainingBridge(tmp_path, lambda _message: None)
    session_id = "68cdc893-6213-49bd-b15a-8dfb5961437e"
    bridge.on_start({
        "sessionId": session_id,
        "url": "rtsp://127.0.0.1:8555/audio",
        "origin": "Driver",
    })

    bridge.on_data({
        "sessionId": session_id,
        "sequence": 1,
        "kind": "context",
        "data": {
            "schemaVersion": 6,
            "contextId": "c1",
            "machineId": "m1",
            "driverSessionId": "d1",
            "occurredAtUtc": "2026-12-03T10:00:00Z",
            "operation": "Fresagem simulada - SemiFinishing",
            "strategy": 2,
            "partMaterial": 1,
            "partMaterialDesignation": "C45",
            "tool": "T07",
            "toolType": 11,
            "toolTypeDesignation": "Ferramenta de corte de aresta única",
            "toolMaterial": 1,
            "toolMaterialDesignation": "Aço rápido (HSS)",
            "toolDiameterMm": 12.5,
            "toolTeethCount": 1,
            "parameters": {
                "spindleSpeed": {"programmedRpm": 1200, "adjustmentPercent": 100, "adjustedRpm": 1200},
                "feedRate": {"programmedMmPerMin": 300, "adjustmentPercent": 95, "adjustedMmPerMin": 285},
            },
            "qualityClassification": 5,
        },
        "positionSeconds": 0,
        "aiMode": 2,
    })

    context = json.loads((tmp_path / session_id / "contexts.jsonl").read_text(encoding="utf-8"))
    assert build_stream_feature_vector(context).tolist() == pytest.approx([1200, 100, 1200, 300, 95, 285, 12.5])
    model_context = bridge._sessions[session_id]["_model_contexts"][0]["context"]
    assert model_context["Operation"] == "Fresagem simulada - SemiFinishing"
    assert model_context["PartMaterial"] == "C45"
    assert model_context["Tool"]["DiameterMm"] == 12.5
    assert model_context["Tool"]["Flutes"] == 1
    assert model_context["Parameters"]["SpindleSpeed"]["AdjustmentPercent"] == 100
    assert model_context["Parameters"]["FeedRate"]["AdjustmentPercent"] == 95
    assert "qualityClassification" not in model_context


def test_initial_context_persistence_is_idempotent_and_rejects_conflicts(tmp_path):
    bridge = SocketTrainingBridge(tmp_path, lambda _message: None)
    session_id = "68cdc893-6213-49bd-b15a-8dfb5961437e"
    revision_id = "7d6a9c5e-6888-4d0e-9f48-4efb6f6ec9e6"
    bridge.on_start({
        "sessionId": session_id,
        "url": "rtsp://127.0.0.1:8555/audio",
        "origin": "Driver",
    })
    payload = {
        "sessionId": session_id,
        "revisionId": revision_id,
        "context": {"programName": "OPERATOR.NC"},
        "receivedAtUtc": "2026-12-03T10:00:00+00:00",
        "aiMode": 1,
    }

    assert bridge.on_initial_context(payload) == "initialContextAccepted"
    assert bridge.on_initial_context(dict(payload)) == "initialContextAccepted"
    persisted = (tmp_path / session_id / "initial_contexts.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(persisted) == 1

    conflict = dict(payload)
    conflict["context"] = {"programName": "OTHER.NC"}
    with pytest.raises(ValueError, match="conflicting initial context revision"):
        bridge.on_initial_context(conflict)


def test_socket_bridge_runs_loaded_classifier_for_each_complete_window(tmp_path):
    bridge = SocketTrainingBridge(
        tmp_path,
        lambda _message: None,
        predictor=_FakeSocketPredictor(),
    )
    session_id = "68cdc893-6213-49bd-b15a-8dfb5961437e"
    bridge.on_start({
        "sessionId": session_id,
        "url": "rtsp://127.0.0.1:8555/audio",
        "origin": "Driver",
        "aiMode": 2,
    })

    bridge.on_audio({"sessionId": session_id, "pcm16le": b"\x00" * WINDOW_BYTES})
    bridge.wait_for_response_idle(session_id)

    predictions = (tmp_path / session_id / "live_predictions.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(predictions) == 1
    row = json.loads(predictions[0])
    assert row["predicted_label"] == "good"
    assert row["model_family"] == "CNN1D-VAE"
    assert row["input_mode"] == "machining_monitor_socket"
    assert bridge.status(session_id)["predictions"] == 1
    bridge.close(wait=True)


def test_ai_mode_one_does_not_run_loaded_classifier(tmp_path):
    bridge = SocketTrainingBridge(
        tmp_path,
        lambda _message: None,
        predictor=_FakeSocketPredictor(),
    )
    session_id = "68cdc893-6213-49bd-b15a-8dfb5961437e"
    bridge.on_start({
        "sessionId": session_id,
        "url": "rtsp://127.0.0.1:8555/audio",
        "origin": "Driver",
        "aiMode": 1,
    })

    bridge.on_audio({"sessionId": session_id, "pcm16le": b"\x00" * WINDOW_BYTES})

    assert bridge.status(session_id)["predictions"] == 0
    assert not (tmp_path / session_id / "live_predictions.jsonl").exists()


def test_existing_active_session_is_restored_without_duplicate_initial_context(tmp_path):
    session_id = "68cdc893-6213-49bd-b15a-8dfb5961437e"
    revision_id = "7d6a9c5e-6888-4d0e-9f48-4efb6f6ec9e6"
    start = {
        "sessionId": session_id,
        "url": "rtsp://127.0.0.1:8555/audio",
        "origin": "Driver",
        "executionId": "execution-1",
    }
    payload = {
        "sessionId": session_id,
        "revisionId": revision_id,
        "context": {"programName": "OPERATOR.NC"},
        "receivedAtUtc": "2026-12-03T10:00:00+00:00",
        "aiMode": 1,
    }

    first = SocketTrainingBridge(tmp_path, lambda _message: None)
    first.on_start(start)
    first.on_initial_context(payload)

    restored = SocketTrainingBridge(tmp_path, lambda _message: None)
    assert restored.on_start(start) == "accepted"
    assert restored.on_initial_context(dict(payload)) == "initialContextAccepted"
    persisted = (tmp_path / session_id / "initial_contexts.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(persisted) == 1
