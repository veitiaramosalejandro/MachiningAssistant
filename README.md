# Machining Assistant

**Five-second machining quality analysis for the Machining Monitor.**

Run the bundled CNN against a stereo WAV, replay the same recording at acquisition speed, or supply an RTSP audio source. The operator display shows the time interval, CNC settings and predicted quality for each complete window.

**[First time here? Open the step-by-step operator guide](docs/operator-guide.md)** · **[Download the printable PDF](docs/operator-guide.pdf)**

## First run

After completing the [Ubuntu setup](docs/operator-guide.md#install), run these commands from the repository root.

```bash
source .venv/bin/activate
python tools/make_demo_input.py --output-dir demo_input
python main.py --mode infer --input-mode file --model cnn \
  --checkpoint models/cnn-quality-demo.pt \
  --wav demo_input/audio_000000.wav --context demo_input/contexts.json
```

The generated recording lasts ten seconds. Expect two five-second results and the paths to `responses.jsonl` and `report.json`. To replay the same input at its recorded speed, change `--input-mode file` to `--input-mode stream`.

| Operator task | Where to start |
|---|---|
| Download the project and open your first terminal | [Install](docs/operator-guide.md#install) |
| Turn raw recordings and quality annotations into training examples | [Build a dataset](docs/operator-guide.md#build-a-dataset) |
| Train a small CNN or LSTM with a complete practice dataset | [Train a model](docs/operator-guide.md#train-a-model) |
| Read a quality grade or a current adjustment value | [Interpret the display](docs/operator-guide.md#read-a-result) |
| Analyze your own audio and CNC context | [Use a plant recording](docs/operator-guide.md#use-a-plant-recording) |
| Replay a WAV, connect to a live RTSP sender or stop a session | [Stream audio](docs/operator-guide.md#stream-audio) |
| Check the input, checkpoint or GPU | [Troubleshooting](docs/operator-guide.md#troubleshooting) |
| Prepare training and integration | [Engineering handoff](docs/operator-guide.md#engineering-handoff) |

## Model and integration status

The package includes the CNN1D-VAE and LSTM-VAE implementations and one compact CNN inference checkpoint. Its five demonstration grades were learned from synthetic interference levels. Validation against inspection grades is required before using a model to assess production quality. Feed and spindle recommendation fields currently return `null`.

File inference and WAV replay accept aligned CNC context. Live RTSP currently receives audio. The planned C# Monitor integration uses the [draft gRPC contract](Integration/proto/machining_analysis_v1.proto).
