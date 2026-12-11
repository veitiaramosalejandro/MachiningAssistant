import json
import wave

from Dataset.Preprocessing.task08_preflight import audit_task08


def _write_session(root, session_id, quality_values, *, adjusted=True):
    folder = root / session_id
    folder.mkdir()
    (folder / "metadata.json").write_text(json.dumps({"duration_seconds": 5.0 * len(quality_values)}), encoding="utf-8")
    annotations = [
        {"timestamp_seconds": index * 5.0, "machine_state": "machining", "quality": quality}
        for index, quality in enumerate(quality_values)
    ]
    (folder / "events.json").write_text(json.dumps({"annotations": annotations}), encoding="utf-8")
    context = {
        "Tool": {"DiameterMm": 12},
        "Parameters": {
            "SpindleSpeed": {"ProgrammedRpm": 1200},
            "FeedRate": {"ProgrammedMmPerMin": 300},
        },
    }
    if adjusted:
        context["Parameters"]["SpindleSpeed"]["AdjustedRpm"] = 1200
        context["Parameters"]["FeedRate"]["AdjustedMmPerMin"] = 300
    (folder / "contexts.json").write_text(
        json.dumps({"contexts": [{"timestamp_seconds": index * 5.0, "context": context} for index in range(len(quality_values))]}),
        encoding="utf-8",
    )
    with wave.open(str(folder / "audio_000000.wav"), "wb") as audio:
        audio.setnchannels(2)
        audio.setsampwidth(2)
        audio.setframerate(44100)
        audio.writeframes(b"\x00\x00\x00\x00" * (44100 * len(quality_values) * 5))


def _write_splits(path, rows):
    path.write_text(
        "recording_id,source_recording_id,split\n" + "\n".join(",".join(row) for row in rows) + "\n",
        encoding="utf-8",
    )


def test_task08_requires_independent_quality_three_sessions_for_val_and_test(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    _write_session(raw, "train-3", [3, 3])
    _write_session(raw, "val-3", [3, 3])
    _write_session(raw, "test-mixed", [3, 4])
    split_csv = tmp_path / "source_splits.csv"
    _write_splits(split_csv, [
        ("train-3", "train-3", "train"),
        ("val-3", "val-3", "val"),
        ("test-mixed", "test-mixed", "test"),
    ])

    report = audit_task08(raw, split_csv)

    assert report["ready_for_task08"] is False
    assert report["pure_target_sessions_by_split"]["val"] == ["val-3"]
    assert report["pure_target_sessions_by_split"]["test"] == []
    assert any(blocker["code"] == "missing_independent_target_session" and blocker["split"] == "test" for blocker in report["blockers"])


def test_task08_reports_missing_adjusted_context_without_inference(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    _write_session(raw, "val-3", [3], adjusted=False)
    _write_session(raw, "test-3", [3])
    split_csv = tmp_path / "source_splits.csv"
    _write_splits(split_csv, [
        ("val-3", "val-3", "val"),
        ("test-3", "test-3", "test"),
    ])

    report = audit_task08(raw, split_csv)

    assert report["ready_for_task08"] is False
    assert any(blocker["code"] == "context_features_incomplete" for blocker in report["blockers"])
    val = next(session for session in report["sessions"] if session["recording_id"] == "val-3")
    assert val["context"]["snapshots_missing_adjusted_features"] == 1


def test_task08_accepts_two_independent_quality_three_sessions(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    _write_session(raw, "val-3", [3, 3])
    _write_session(raw, "test-3", [3, 3])
    split_csv = tmp_path / "source_splits.csv"
    _write_splits(split_csv, [
        ("val-3", "val-3", "val"),
        ("test-3", "test-3", "test"),
    ])

    report = audit_task08(raw, split_csv)

    assert report["ready_for_task08"] is True
    assert report["blockers"] == []
