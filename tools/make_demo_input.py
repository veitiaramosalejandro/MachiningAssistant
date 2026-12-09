"""Generate ten seconds of synthetic stereo PCM and a matching CNC context."""
import argparse
from array import array
import json
import math
from pathlib import Path
import sys
import wave


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    directory = args.output_dir
    directory.mkdir(parents=True, exist_ok=True)
    wav_path = directory / "audio_000000.wav"
    context_path = directory / "contexts.json"
    if wav_path.exists() or context_path.exists():
        parser.error("Choose a directory without an existing audio_000000.wav or contexts.json.")

    rate = 44100
    pcm = array("h")
    for frame in range(10 * rate):
        phase = 2 * math.pi * frame / rate
        left = round(300 * math.sin(180 * phase))
        right = round(180 * math.sin(90 * phase))
        if frame >= 5 * rate:
            right += round(440 * math.sin(1000 * phase))
        pcm.extend((left, right))
    if sys.byteorder != "little":
        pcm.byteswap()
    with wave.open(str(wav_path), "wb") as target:
        target.setparams((2, 2, rate, 0, "NONE", "not compressed"))
        target.writeframes(pcm.tobytes())

    context = {
        "PartMaterial": "Steel",
        "Operation": "Roughing",
        "Strategy": "Vortex",
        "Tool": {"Type": "End mill", "DiameterMm": 12, "Flutes": 5},
        "Parameters": {
            "FeedRate": {"AdjustmentPercent": 100},
            "SpindleSpeed": {"AdjustmentPercent": 100},
        },
    }
    document = {"schema_version": 1, "time_reference": "wav_seconds",
                "contexts": [{"timestamp_seconds": 0, "context": context}]}
    context_path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    print(wav_path)
    print(context_path)


if __name__ == "__main__":
    main()
