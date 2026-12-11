import pytest

from Dataset.Preprocessing.split_coverage import audit_split_coverage


def _rows():
    return [
        {"split": split, "label": label, "source_recording_id": f"{split}-{label}"}
        for split in ("train", "val", "test")
        for label in ("2", "3", "4", "5")
    ]


def test_audit_reports_missing_class_support_without_mutating_rows():
    rows = _rows()
    rows = [row for row in rows if not (row["split"] == "test" and row["label"] == "3")]

    report = audit_split_coverage(rows, ("2", "3", "4", "5"))

    assert report["ready_for_training"] is False
    assert report["missing_support"]["test"] == {"3": 1}
    assert all("source_recording_id" in row for row in rows)


def test_audit_detects_source_recording_leakage():
    rows = _rows()
    rows[0]["source_recording_id"] = "shared-session"
    rows[4]["source_recording_id"] = "shared-session"

    report = audit_split_coverage(rows, ("2", "3", "4", "5"))

    assert report["ready_for_training"] is False
    assert report["source_split_leakage"] == {"shared-session": ["train", "val"]}


def test_audit_accepts_complete_independent_coverage():
    report = audit_split_coverage(_rows(), ("2", "3", "4", "5"), min_support=1)

    assert report["ready_for_training"] is True
    assert report["missing_support"] == {"train": {}, "val": {}, "test": {}}


def test_audit_can_use_quality_score_field():
    rows = [{**row, "quality_score": row["label"]} for row in _rows()]

    report = audit_split_coverage(
        rows,
        ("2", "3", "4", "5"),
        label_field="quality_score",
    )

    assert report["label_field"] == "quality_score"
    assert report["ready_for_training"] is True


@pytest.mark.parametrize("value", (0, -1, True))
def test_audit_rejects_invalid_minimum_support(value):
    with pytest.raises(ValueError, match="min_support"):
        audit_split_coverage(_rows(), ("2", "3", "4", "5"), min_support=value)
