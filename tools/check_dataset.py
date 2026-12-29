"""Check a prepared index using the same sample and split rules as training."""
import argparse
from collections import Counter
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from Dataset.Preprocessing.fourclass_data import load_manifest, load_recorded_quality


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Prepared dataset folder")
    parser.add_argument("--target", choices=("demo", "recorded"), default="demo",
                        help="Check five generated labels or recorded scores (default: demo)")
    args = parser.parse_args()
    directory = args.data_dir.expanduser().resolve()
    if args.target == "recorded":
        index = directory / "segments.csv"
    else:
        index = directory / "samples.csv"
    try:
        if args.target == "recorded":
            _, rows = load_recorded_quality(directory, csv_path=index)
        else:
            rows = load_manifest(directory, csv_path=index)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Dataset check failed: {error}\n")

    print(f"Index: {index}")
    print(f"{'Split':<8} {'Sources':>7} {'Rows':>7}   Labels (count)")
    for split in ("train", "val", "test"):
        subset = [row for row in rows if row["split"] == split]
        sources = {row["source_recording_id"] for row in subset}
        counts = Counter(row["label"] for row in subset)
        labels = ", ".join(f"{name} ({n})" for name, n in sorted(counts.items()))
        print(f"{split:<8} {len(sources):>7} {len(subset):>7}   {labels}")
    print(f"Ready for {args.target} training: {len(rows)} indexed samples.")
    print("All indexed WAV paths exist. Source IDs are disjoint across the three splits.")


if __name__ == "__main__":
    main()
