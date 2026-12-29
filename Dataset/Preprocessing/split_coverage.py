"""Validate class support and source-session separation before training."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from typing import Iterable, Mapping


DEFAULT_SPLITS = ("train", "val", "test")


def audit_split_coverage(
    rows: Iterable[Mapping[str, object]],
    class_names: Iterable[str],
    *,
    min_support: int = 1,
    splits: Iterable[str] = DEFAULT_SPLITS,
    label_field: str = "label",
) -> dict:
    """Return a deterministic coverage report without changing the dataset."""
    names = tuple(class_names)
    target_splits = tuple(splits)
    if not names or len(set(names)) != len(names):
        raise ValueError("class_names must be non-empty and unique")
    if not target_splits or len(set(target_splits)) != len(target_splits):
        raise ValueError("splits must be non-empty and unique")
    if not isinstance(label_field, str) or not label_field.strip():
        raise ValueError("label_field must be a non-empty string")
    if not isinstance(min_support, int) or isinstance(min_support, bool) or min_support < 1:
        raise ValueError("min_support must be a positive integer")

    materialized = list(rows)
    counts = {split: Counter() for split in target_splits}
    source_splits: dict[str, set[str]] = defaultdict(set)
    invalid_rows = []
    unexpected_labels = Counter()
    for index, row in enumerate(materialized):
        if not isinstance(row, Mapping):
            invalid_rows.append(index)
            continue
        split = row.get("split")
        value = row.get(label_field)
        label = str(value).strip() if value is not None and str(value).strip() else None
        source = row.get("source_recording_id")
        if split in counts and label in names:
            counts[split][label] += 1
        elif split in counts and label is not None:
            unexpected_labels[label] += 1
        if source is not None and split in counts:
            source_splits[str(source)].add(str(split))

    missing = {
        split: {
            label: max(0, min_support - counts[split][label])
            for label in names
            if counts[split][label] < min_support
        }
        for split in target_splits
    }
    leakage = {
        source: sorted(splits_for_source)
        for source, splits_for_source in sorted(source_splits.items())
        if len(splits_for_source) > 1
    }
    ready = not invalid_rows and not unexpected_labels and not leakage and not any(missing.values())
    return {
        "schema_version": 1,
        "class_names": list(names),
        "splits": list(target_splits),
        "label_field": label_field,
        "min_support_per_class": min_support,
        "counts": {split: {label: counts[split][label] for label in names} for split in target_splits},
        "missing_support": missing,
        "unexpected_labels": dict(unexpected_labels),
        "source_split_leakage": leakage,
        "invalid_row_indexes": invalid_rows,
        "ready_for_training": ready,
    }


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True, help="Prepared segments.csv")
    parser.add_argument("--class-names", required=True, help="Comma-separated class names, e.g. 2,3,4,5")
    parser.add_argument("--label-field", default="quality_score", help="CSV field used for class coverage")
    parser.add_argument("--min-support", type=int, default=1)
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    args = parser.parse_args(argv)
    report = audit_split_coverage(
        _read_csv(args.csv.expanduser().resolve()),
        [name.strip() for name in args.class_names.split(",") if name.strip()],
        min_support=args.min_support,
        label_field=args.label_field,
    )
    serialized = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output is not None:
        output = args.output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(serialized, encoding="utf-8")
    print(serialized, end="")
    return 0 if report["ready_for_training"] else 2


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["DEFAULT_SPLITS", "audit_split_coverage", "main"]
