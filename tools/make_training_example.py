"""Create a small, isolated synthetic practice dataset for the operator guide."""
import argparse
from array import array
import csv
import json
import math
from pathlib import Path
import sys
import tempfile
import wave


RATE = 44_100
SECONDS = 6
RECORDINGS = (("train", 183, 91), ("val", 229, 107), ("test", 307, 151))


def write_waveform(path, left_hz, right_hz, grades=None):
    samples = array("h")
    duration = 12 if grades else SECONDS
    for frame in range(RATE * duration):
        phase = math.tau * frame / RATE
        left = round(500 * math.sin(left_hz * phase) + 60 * math.sin(47 * phase))
        right = round(270 * math.cos(right_hz * phase) + 45 * math.sin(79 * phase))
        if grades:
            grade = grades[0] if frame < 5 * RATE else grades[1]
            if grade == 2:
                right += round(120 * math.sin(683 * phase))
        samples.extend((left, right))
    if sys.byteorder != "little":
        samples.byteswap()
    with wave.open(str(path), "wb") as target:
        target.setparams((2, 2, RATE, 0, "NONE", "not compressed"))
        target.writeframes(samples.tobytes())


def write_annotated_sidecars(folder, grades):
    """Write fictitious, time-aligned examples of the recording export format."""
    context = {"PartMaterial": "Steel", "Operation": "Roughing", "Strategy": "Vortex",
               "Tool": {"Type": "End mill", "DiameterMm": 12, "Flutes": 5},
               "Parameters": {"FeedRate": {"AdjustmentPercent": 100},
                              "SpindleSpeed": {"AdjustmentPercent": 100}}}
    annotations = [
        {"timestamp_seconds": second, "machine_state": "machining", "quality": grade,
         "observations": "Fictional example score for this generated waveform."}
        for second, grade in zip((0, 5), grades)
    ]
    for name, body in (("contexts.json", {"contexts": [{"timestamp_seconds": 0, "context": context}]}),
                       ("events.json", {"annotations": annotations})):
        document = {"schema_version": 1, "time_reference": "wav_seconds", **body}
        (folder / name).write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotated", action="store_true",
                        help="Generate twelve-second recordings with timed fictional grades 2 and 4.")
    parser.add_argument("--output-dir", type=Path, default=Path("training_practice"),
                        help="New practice folder; an existing folder is never reused.")
    args = parser.parse_args()
    target = args.output_dir.expanduser().resolve()
    if target.exists():
        parser.error(f"{target} already exists. Use the existing practice files or choose a new folder.")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        staged = Path(temp) / "practice"
        staged.mkdir()
        with (staged / "source_splits.csv").open("w", newline="", encoding="utf-8") as table:
            writer = csv.writer(table)
            writer.writerow(("recording_id", "source_recording_id", "split"))
            for split, left_hz, right_hz in RECORDINGS:
                name = f"practice_{split}"
                folder = staged / "raw" / name
                folder.mkdir(parents=True)
                if args.annotated:
                    grades = (4, 2) if split == "val" else (2, 4)
                    write_waveform(folder / "audio_000000.wav", left_hz, right_hz, grades)
                    write_annotated_sidecars(folder, grades)
                    metadata = {"Notes": "Generated recording for the dataset construction exercise."}
                else:
                    write_waveform(folder / "audio_000000.wav", left_hz, right_hz)
                    metadata = {"Context": {"PartMaterial": "Steel", "Operation": "Roughing",
                                            "Strategy": "Vortex", "Notes": "Synthetic training exercise."}}
                (folder / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
                writer.writerow((name, name, split))
        staged.rename(target)
    if args.annotated:
        print("Created three synthetic twelve-second recordings with fictional grades 2 and 4.")
    else:
        print("Created three synthetic six-second recordings.")
    print(target / "source_splits.csv")


if __name__ == "__main__":
    main()
