"""Train a model or run inference on a WAV, WAV replay, or live RTSP audio."""
from __future__ import annotations

import argparse
from datetime import datetime
import math
from pathlib import Path
import re
import subprocess
import sys
from zoneinfo import ZoneInfo

from training_support import timestamped_training_root
from Dataset.Preprocessing.active_dataset import resolve_dataset_dir


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_DIRECTORIES = {"cnn": "CNN1D-VAE", "lstm": "LSTM-VAE"}
WORKFLOWS = {
    "reconstruction": ("run_demo.py", "--output-dir", "WAV reconstruction training"),
    "msm": ("train_msm.py", "--output", "MSM three-class classification training"),
    "classification": ("train_fourclass.py", "--output-dir", "5-second WAV classification training"),
    "fourclass": ("train_fourclass.py", "--output-dir", "5-second WAV classification training"),
}


def project_path(value: Path) -> Path:
    value = value.expanduser()
    return (value if value.is_absolute() else PROJECT_ROOT / value).resolve()


def run_command(command: list[str], model_directory: str) -> int:
    try:
        result = subprocess.run(command, cwd=PROJECT_ROOT, shell=False)
    except KeyboardInterrupt:
        print('Run interrupted.', file=sys.stderr)
        return 130
    if result.returncode:
        print(f"{model_directory} failed with exit code {result.returncode}.", file=sys.stderr)
    return result.returncode


def run_multi_rtsp(arguments: list[str]) -> int:
    # Let the supervisor handle Ctrl+C and close every recording before returning.
    from Integration.rtsp_multi import main as multi_main
    return multi_main(arguments)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Other options are forwarded to the selected training or prediction script.\n"
            "Relative paths are interpreted from this project root.\n\n"
            "Examples:\n"
            "  python main.py --mode train --task classification --model cnn --epochs 200\n"
            "  python main.py --mode train --task classification --model lstm --epochs 200\n"
            "  python main.py --mode train --task classification --model lstm --csv /path/to/samples.csv --epochs 20\n"
            "  python main.py --mode train --task classification --model both --with-context --quality-target recorded\n"
            "  python main.py --mode infer --input-mode file --model cnn --checkpoint /path/to/best.pt --wav /path/to/recording.wav\n"
            "  python main.py --mode infer --input-mode stream --model lstm --checkpoint /path/to/best.pt --wav /path/to/recording.wav\n"
            "  python main.py --mode infer --input-mode rtsp --model cnn --checkpoint /path/to/best.pt --rtsp-url rtsp://HOST:8554/audio\n"
            "  python main.py --mode infer --input-mode rtsp --rtsp-config Integration/rtsp_streams.example.json\n"
            "  python main.py --mode monitor-socket --model cnn --checkpoint models/cnn-quality-demo.pt\n"
            "  python main.py --mode train --model cnn --epochs 3\n"
            "  python main.py --mode train --model both --epochs 3\n"
            "  python main.py --mode train --model cnn --epochs 200 --eval-every 20\n"
            "  python main.py --mode train --model cnn --resume /path/to/last.pt --epochs 300\n"
            "  python main.py --mode predict --model cnn --checkpoint runs/reconstruction/cnn/smoke_trained.pt --wav Dataset/Data/20261012_124615/audio_000000.wav\n"
            "  python main.py --mode stream --model cnn --checkpoint runs/reconstruction/cnn/smoke_trained.pt --wav Dataset/Data/20261012_124615/audio_000000.wav --chunk-ms 20\n"
            "  python main.py --mode train --model cnn --task msm --prepared /path/to/prepared --epochs 30\n\n"
            "In PyCharm, run main.py and enter the desired mode, model, and file options in Parameters."
        ),
    )
    parser.add_argument("--mode", choices=["train", "infer", "predict", "stream", "monitor-socket"], default="train",
                        help="train: fit weights (default); infer: predict with file or stream input; predict/stream: legacy commands")
    parser.add_argument("--input-mode", choices=["file", "stream", "rtsp"],
                        help="Infer only: file processes a WAV (default); stream replays a WAV; rtsp receives live network audio")
    parser.add_argument("--model", type=str.lower,
                        help="RTSP: registered model name or config defaults; other workflows: cnn, lstm, or both (training only)")
    parser.add_argument("--model-plugin", type=Path, action='append',
                        help="RTSP only: repeat to load local Python model adapters")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"],
                        help="Default auto: probe CUDA and use it when usable, otherwise CPU; optionally force cpu or cuda")
    parser.add_argument("--task", choices=list(WORKFLOWS),
                        help="Default: classification for infer, reconstruction otherwise. classification: 5-second WAV classes; fourclass: alias; reconstruction: WAV VAE; msm: MSM classification")
    parser.add_argument("--output-dir", type=Path,
                        help="Output root: live RTSP defaults to RTSP_Recordings; named/multiple streams use <timestamp>/multi_stream")
    parser.add_argument("--resume", type=Path,
                        help="Train only: resume one model from a checkpoint into a new timestamped directory")
    parser.add_argument("--checkpoint", type=Path,
                        help="Inference: checkpoint matching the selected model and task")
    parser.add_argument("--wav", type=Path,
                        help="Inference: 44.1 kHz stereo PCM16 WAV to process")
    parser.add_argument("--context", type=Path,
                        help="WAV classification: CNC context JSON on the WAV timeline, or a static context")
    parser.add_argument("--with-context", action=argparse.BooleanOptionalAction, default=None,
                        help="Classification training: combine the waveform with machining context")
    parser.add_argument("--context-data-dir", type=Path,
                        help="Classification training: context root indexed by recording_id (default Dataset/Data)")
    parser.add_argument("--quality-target", choices=('csv', 'recorded'),
                        help="Classification training: use CSV class labels or recorded scores in segments.csv")
    parser.add_argument("--rtsp-url", action='append',
                        help="RTSP inference: repeat this option to run multiple stream addresses concurrently")
    parser.add_argument("--rtsp-config", type=Path,
                        help="RTSP inference: JSON file containing named streams; use instead of --rtsp-url")
    parser.add_argument("--duration", type=float,
                        help="RTSP only: process this many seconds of decoded audio; omit to run until Ctrl+C")
    parser.add_argument("--timeout", type=float,
                        help="RTSP only: stop after this many seconds without decoded audio (default 10)")
    parser.add_argument("--ffmpeg",
                        help="RTSP only: FFmpeg executable name or path (default ffmpeg)")
    parser.add_argument("--host", help="MachiningMonitor socket bind address (monitor-socket only)")
    parser.add_argument("--port", type=int, help="MachiningMonitor socket TLS port (monitor-socket only)")
    parser.add_argument("--certificate", type=Path, help="Analyzer TLS certificate (monitor-socket only)")
    parser.add_argument("--private-key", type=Path, help="Analyzer TLS private key (monitor-socket only)")
    parser.add_argument("--training-root", type=Path, help="Socket capture root (monitor-socket only)")
    parser.add_argument("--training-data-root", type=Path, help="Socket learning dataset/job root (monitor-socket only)")
    parser.add_argument("--training-split", choices=("train", "val", "test"), help="Split assigned to new aiMode=1 sessions")
    parser.add_argument("--training-epochs", type=int, help="Epochs for automatic CNN1D-VAE training")
    parser.add_argument("--training-device", choices=("auto", "cpu", "cuda"), help="Device for automatic training")
    parser.add_argument("--training-with-context", action=argparse.BooleanOptionalAction, default=None,
                        help="Automatic training: include the recorded CNC context")
    parser.add_argument("--training-predict-overrides", action=argparse.BooleanOptionalAction, default=None,
                        help="Automatic training: add spindle/feed heads from observed targets")
    parser.add_argument("--training-min-labeled-windows", type=int,
                        help="Minimum eligible five-second windows before automatic training")
    parser.add_argument("--auto-train-on-stop", action=argparse.BooleanOptionalAction, default=None,
                        help="Monitor socket: export and train aiMode=1 sessions after analysis.stop")
    parser.add_argument("--auto-promote", action=argparse.BooleanOptionalAction, default=None,
                        help="Monitor socket: use a successfully trained checkpoint for future aiMode=2 sessions")
    parser.add_argument("--audio-transport", choices=("tcp", "udp"), help="RTSP transport used by the socket worker")
    parser.add_argument("--audio-chunk-ms", type=int, help="Socket RTSP chunk size in milliseconds")
    parser.add_argument("--threads", type=int, help="PyTorch thread count for monitor-socket")
    parser.add_argument("--output", type=Path,
                        help="Legacy prediction/reconstruction: exact output JSON/JSONL path; classification infer uses --output-dir")
    parser.add_argument("--max-windows", type=int,
                        help="Prediction only: maximum complete windows; default 0 processes the entire WAV")
    parser.add_argument("--chunk-ms", type=float,
                        help="Stream only: incoming chunk duration in milliseconds (default 20)")
    parser.add_argument("--realtime", action=argparse.BooleanOptionalAction, default=None,
                        help="Stream only: replay at recorded timing (default); --no-realtime runs quickly")
    parser.add_argument("--report", type=Path,
                        help="Stream only: summary JSON; default <output-stem>_report.json")
    parser.add_argument("--reference-json", type=Path,
                        help="Stream only: optional full offline prediction JSON for the same WAV and checkpoint")
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments:
        parser.print_help()
        return 0
    args, extra_arguments = parser.parse_known_args(arguments)
    if args.mode == "monitor-socket":
        if args.model not in (None, "cnn", "lstm"):
            parser.error("monitor-socket --model must be cnn or lstm when a checkpoint is supplied")
        if args.checkpoint is not None and args.model is None:
            parser.error("monitor-socket requires --model when --checkpoint is supplied")
        if args.input_mode is not None or args.task not in (None, "classification"):
            parser.error("monitor-socket accepts a classification checkpoint and no --input-mode")
        if extra_arguments:
            parser.error(f"Unknown monitor-socket options: {' '.join(extra_arguments)}")
        checkpoint = project_path(args.checkpoint) if args.checkpoint is not None else None
        if checkpoint is not None and not checkpoint.is_file():
            parser.error(f"Checkpoint file not found: {checkpoint}")
        socket_arguments = []
        if args.model is not None:
            socket_arguments.extend(["--model", args.model])
        if checkpoint is not None:
            socket_arguments.extend(["--checkpoint", str(checkpoint)])
        socket_arguments.extend(["--device", args.device or "auto"])
        for option, value in (
            ("--host", args.host), ("--port", args.port), ("--certificate", args.certificate),
            ("--private-key", args.private_key), ("--training-root", args.training_root),
            ("--training-data-root", args.training_data_root), ("--training-split", args.training_split),
            ("--training-epochs", args.training_epochs), ("--training-device", args.training_device),
            ("--training-min-labeled-windows", args.training_min_labeled_windows),
            ("--audio-transport", args.audio_transport), ("--audio-chunk-ms", args.audio_chunk_ms),
            ("--threads", args.threads),
        ):
            if value is not None:
                socket_arguments.extend([option, str(project_path(value) if option in ("--certificate", "--private-key", "--training-root", "--training-data-root") else value)])
        for option, value in (("--training-with-context", args.training_with_context),
                              ("--training-predict-overrides", args.training_predict_overrides),
                              ("--auto-train-on-stop", args.auto_train_on_stop),
                              ("--auto-promote", args.auto_promote)):
            if value is not None:
                socket_arguments.append(option if value else "--no-" + option[2:])
        from Integration.machining_monitor_socket import main as socket_main
        print(f"Socket model: {args.model or 'capture-only'}; checkpoint: {checkpoint or 'none'}", flush=True)
        return socket_main(socket_arguments)
    if args.threads is not None:
        # ``--threads`` predates monitor-socket and is forwarded to the
        # selected inference/RTSP runner in the existing workflows.
        extra_arguments.extend(["--threads", str(args.threads)])
    infer_requested = args.mode == 'infer'
    if args.input_mode is not None and not infer_requested:
        parser.error('--input-mode requires --mode infer.')
    if args.task is None:
        args.task = 'classification' if infer_requested else 'reconstruction'
    if args.task == "fourclass":
        args.task = "classification"
    if infer_requested:
        args.input_mode = args.input_mode or 'file'
        args.mode = 'stream' if args.input_mode in ('stream', 'rtsp') else 'predict'
    rtsp_requested = infer_requested and args.input_mode == 'rtsp'
    if not rtsp_requested and args.model not in (*MODEL_DIRECTORIES, 'both'):
        parser.error('--model is required and must be cnn, lstm, or both for this workflow.')
    if rtsp_requested and args.model is not None and not re.fullmatch(r'[a-z][a-z0-9_-]*', args.model):
        parser.error('--model must be a registered name using English letters, numbers, _ or -.')
    if extra_arguments and extra_arguments[0] == "--":
        extra_arguments = extra_arguments[1:]
    reserved = {"--mode", "--input-mode", "--model", "--device", "--task", "--output", "--output-dir", "--checkpoint", "--wav", "--max-windows",
                "--chunk-ms", "--report", "--reference-json", "--resume", "--realtime", "--no-realtime",
                "--rtsp-url", "--rtsp-config", "--model-plugin", "--duration", "--timeout", "--ffmpeg",
                "--context", "--with-context", "--no-with-context", "--context-data-dir", "--quality-target"}
    if any(value.split("=", 1)[0] in reserved for value in extra_arguments):
        parser.error("Place mode, model, checkpoint, WAV, and output options before the -- separator.")
    if args.device is not None:
        extra_arguments.extend(['--device', args.device])
    if any(value is not None for value in (args.with_context, args.context_data_dir, args.quality_target)):
        if args.mode != 'train' or args.task != 'classification':
            parser.error('--with-context, --context-data-dir and --quality-target require classification training.')
        if args.with_context is not None:
            extra_arguments.append('--with-context' if args.with_context else '--no-with-context')
        if args.context_data_dir is not None:
            extra_arguments.extend(['--context-data-dir', str(project_path(args.context_data_dir))])
        if args.quality_target is not None:
            extra_arguments.extend(['--quality-target', args.quality_target])
    if args.context is not None:
        if args.mode == 'train' or args.task != 'classification' or rtsp_requested:
            parser.error('--context is for WAV classification. For training use --with-context and --context-data-dir.')
        context = project_path(args.context)
        if not context.is_file():
            parser.error(f'Context JSON file not found: {context}')
        extra_arguments.extend(['--context', str(context)])

    output_root = project_path(args.output_dir) if args.output_dir is not None else (
        PROJECT_ROOT / ('RTSP_Recordings' if rtsp_requested else 'runs'))
    if args.mode != 'train' and args.resume is not None:
        parser.error('--resume requires --mode train.')
    if rtsp_requested:
        if args.model == 'both' or args.task not in ('classification', 'reconstruction'):
            parser.error('Each RTSP stream uses one registered model and classification or reconstruction.')
        if args.rtsp_url and args.rtsp_config is not None:
            parser.error('Choose repeated --rtsp-url options or --rtsp-config, not both.')
        if not args.rtsp_url and args.rtsp_config is None:
            parser.error('RTSP inference requires --rtsp-url or --rtsp-config.')
        if args.rtsp_config is None and (args.checkpoint is None or args.model is None):
            parser.error('--rtsp-url requires --model and --checkpoint; named configs can set them per stream.')
        if any(value is not None for value in (args.wav, args.output, args.report,
                                               args.reference_json, args.realtime, args.max_windows)):
            parser.error('RTSP uses --rtsp-url, --duration and --output-dir; omit WAV/replay/output-file options.')
        for name, value in (('--duration', args.duration), ('--timeout', args.timeout), ('--chunk-ms', args.chunk_ms)):
            if value is not None and (not math.isfinite(value) or value <= 0):
                parser.error(f'{name} must be a finite positive number.')
        checkpoint = project_path(args.checkpoint) if args.checkpoint is not None else None
        if checkpoint is not None and not checkpoint.is_file():
            parser.error(f'Checkpoint file not found: {checkpoint}')
        config = project_path(args.rtsp_config) if args.rtsp_config is not None else None
        if config is not None and not config.is_file():
            parser.error(f'RTSP config file not found: {config}')
        urls = args.rtsp_url or []
        multi_stream = config is not None or len(urls) > 1
        stamp = datetime.now(ZoneInfo('Europe/Lisbon')).strftime('%Y-%m-%d_%H-%M-%S_%f')
        output = output_root / stamp / 'multi_stream' if multi_stream else output_root / stamp / args.task / args.model
        runner_arguments = [*extra_arguments, '--task', args.task, '--output-dir', str(output)]
        if args.model is not None:
            runner_arguments.extend(['--model', args.model])
        if checkpoint is not None:
            runner_arguments.extend(['--checkpoint', str(checkpoint)])
        for plugin in args.model_plugin or []:
            path = project_path(plugin)
            if not path.is_file():
                parser.error(f'Model plugin file not found: {path}')
            runner_arguments.extend(['--model-plugin', str(path)])
        if config is not None:
            runner_arguments.extend(['--config', str(config)])
        else:
            for url in urls:
                runner_arguments.extend(['--url', url])
        for name, value in (('--duration', args.duration), ('--timeout', args.timeout),
                            ('--chunk-ms', args.chunk_ms), ('--ffmpeg', args.ffmpeg)):
            if value is not None:
                runner_arguments.extend([name, str(value)])
        if checkpoint is not None:
            print(f'Checkpoint: {checkpoint}', flush=True)
        print(f'Output: {output}', flush=True)
        if multi_stream:
            return run_multi_rtsp(runner_arguments)
        command = [sys.executable, str(PROJECT_ROOT / 'Integration' / 'rtsp_infer.py'), *runner_arguments]
        return run_command(command, MODEL_DIRECTORIES.get(args.model, args.model))
    if any(value is not None for value in (args.rtsp_url, args.rtsp_config, args.model_plugin, args.duration, args.timeout, args.ffmpeg)):
        parser.error('RTSP addresses, configs, model plugins, duration, timeout and FFmpeg require --mode infer --input-mode rtsp.')
    if args.mode != "stream" and any(value is not None for value in (args.chunk_ms, args.report, args.reference_json, args.realtime)):
        parser.error("--chunk-ms, --report, --reference-json, and --realtime/--no-realtime require --mode infer --input-mode stream (or legacy --mode stream).")
    if args.mode in ("predict", "stream"):
        if args.model == "both":
            parser.error("Prediction requires one model (cnn or lstm) and its matching checkpoint.")
        if args.task == "msm":
            parser.error("MSM classification requires prepared Sound0/Acc0 input.")
        if args.task == "classification" and args.reference_json is not None:
            parser.error("--reference-json uses the reconstruction JSON format; omit it for classification.")
        if args.task == "classification" and args.max_windows is not None:
            parser.error("Classification processes complete 5-second windows; omit --max-windows.")
        if args.checkpoint is None or args.wav is None:
            parser.error("Prediction requires both --checkpoint and --wav.")
        if args.max_windows is not None and args.max_windows < 0:
            parser.error("--max-windows must be nonnegative; use 0 for all complete windows.")
        if args.mode == "stream" and args.max_windows is not None:
            parser.error("--max-windows applies to predict mode. Stream replay reads the entire WAV.")
        checkpoint, wav = project_path(args.checkpoint), project_path(args.wav)
        for label, path in [("Checkpoint", checkpoint), ("WAV", wav)]:
            if not path.is_file():
                parser.error(f"{label} file not found: {path}")
        streaming = args.mode == "stream"
        if infer_requested and args.task == 'classification':
            if args.output is not None or args.report is not None:
                parser.error('Classification inference saves responses.jsonl and report.json; choose their output root with --output-dir.')
            chunk_ms = args.chunk_ms if args.chunk_ms is not None else 20.0
            if not math.isfinite(chunk_ms) or chunk_ms <= 0:
                parser.error('--chunk-ms must be a finite positive number.')
            stamp = datetime.now(ZoneInfo('Europe/Lisbon')).strftime('%Y-%m-%d_%H-%M-%S_%f')
            output = output_root / 'inference' / stamp / 'classification' / args.model / args.input_mode
            command = [sys.executable, str(PROJECT_ROOT / 'Integration' / 'simulate_monitor.py'),
                       *extra_arguments, '--mode', 'infer', '--input-mode', args.input_mode,
                       '--model', args.model, '--checkpoint', str(checkpoint), '--wav', str(wav),
                       '--output-dir', str(output)]
            if streaming:
                command.extend(['--chunk-ms', f'{chunk_ms:g}',
                                '--no-realtime' if args.realtime is False else '--realtime'])
            print(f'Checkpoint: {checkpoint}', flush=True)
            print(f'WAV: {wav}', flush=True)
            return run_command(command, MODEL_DIRECTORIES[args.model])
        prediction_root = output_root / ("stream" if streaming else "prediction")
        if args.task == "classification":
            # Generated classes share recording directories and segment names.
            # Retain their enclosing class directory in output paths only.
            prediction_root = prediction_root / "classification" / args.model / wav.parent.parent.name
        else:
            prediction_root = prediction_root / args.model
        output = project_path(args.output) if args.output is not None else (
            prediction_root / wav.parent.name /
            f"{wav.stem}_{checkpoint.stem}.{'jsonl' if streaming else 'json'}"
        )
        if output in (checkpoint, wav):
            parser.error("The output JSON must not overwrite the checkpoint or input WAV.")
        model_directory = MODEL_DIRECTORIES[args.model]
        if streaming:
            chunk_ms = args.chunk_ms if args.chunk_ms is not None else 20.0
            if not math.isfinite(chunk_ms) or chunk_ms <= 0:
                parser.error("--chunk-ms must be a finite positive number.")
            report = project_path(args.report) if args.report is not None else output.with_name(f"{output.stem}_report.json")
            reference = project_path(args.reference_json) if args.reference_json is not None else None
            if reference is not None and not reference.is_file():
                parser.error(f"Offline reference JSON not found: {reference}")
            if report in (checkpoint, wav, output) or (reference is not None and reference in (output, report)):
                parser.error("Stream output and report must be distinct and must not overwrite input files.")
            stream_script = "stream_classification.py" if args.task == "classification" else "stream_wav.py"
            realtime = args.realtime is not False
            pacing = ["--realtime"] if realtime else (["--no-realtime"] if args.task == "classification" else [])
            command = [sys.executable, str(PROJECT_ROOT / model_directory / stream_script),
                       *extra_arguments, "--checkpoint", str(checkpoint), "--wav", str(wav),
                       "--chunk-ms", f"{chunk_ms:g}", *pacing, "--output", str(output), "--report", str(report)]
            if reference is not None:
                command.extend(["--reference-json", str(reference)])
            task_name = "WAV streaming classification" if args.task == "classification" else "WAV streaming prediction"
        elif args.task == "classification":
            command = [sys.executable, str(PROJECT_ROOT / model_directory / "predict_fourclass.py"),
                       *extra_arguments, "--checkpoint", str(checkpoint), "--wav", str(wav),
                       "--output", str(output)]
            task_name = "5-second WAV classification prediction"
        else:
            command = [sys.executable, str(PROJECT_ROOT / model_directory / "predict.py"),
                       *extra_arguments, "--checkpoint", str(checkpoint), "--wav", str(wav),
                       "--max-windows", str(args.max_windows if args.max_windows is not None else 0),
                       "--output", str(output)]
            task_name = "WAV reconstruction prediction"
        print('-' * 64, flush=True)
        if infer_requested:
            print(f'Mode: infer; Input: {args.input_mode}', flush=True)
        print(f"Model: {model_directory}; Task: {task_name}", flush=True)
        print(f"Checkpoint: {checkpoint}", flush=True)
        print(f"WAV: {wav}", flush=True)
        if streaming:
            print(f"Replay: {'real-time' if realtime else 'fast'} WAV input; Chunk size: {chunk_ms:g} ms", flush=True)
        print(f"Output: {output}", flush=True)
        if streaming:
            print(f"Report: {report}", flush=True)
        return run_command(command, model_directory)

    if any(value is not None for value in (args.checkpoint, args.wav, args.output, args.max_windows)):
        parser.error("--checkpoint, --wav, and --output require inference; --max-windows requires file reconstruction prediction. Use --output-dir for training results.")
    resume = project_path(args.resume) if args.resume is not None else None
    if resume is not None:
        if args.model == 'both':
            parser.error('--resume requires one model (cnn or lstm) and its matching checkpoint.')
        if not resume.is_file():
            parser.error(f'Resume checkpoint not found: {resume}')
    if (args.task == 'classification' and resume is None
            and not any(value.split('=', 1)[0] in ('--data-dir', '--csv') for value in extra_arguments)):
        # Pin one prepared version for this invocation, including --model both.
        extra_arguments = [*extra_arguments, '--data-dir', str(resolve_dataset_dir())]
    session = timestamped_training_root(output_root)
    selected = ["cnn", "lstm"] if args.model == "both" else [args.model]
    script_name, output_option, task_name = WORKFLOWS[args.task]

    for model in selected:
        model_directory = MODEL_DIRECTORIES[model]
        script = PROJECT_ROOT / model_directory / script_name
        output = session / args.task / model
        command = [sys.executable, str(script), *extra_arguments, output_option, str(output)]
        if resume is not None:
            command.extend(['--resume', str(resume)])
        print(f"Model: {model_directory}; Task: {task_name}", flush=True)
        print(f"Output: {output}", flush=True)
        if resume is not None:
            print(f'Resume: {resume}', flush=True)
        returncode = run_command(command, model_directory)
        if returncode:
            if returncode == 130 and (output/'last.pt').is_file():
                print(f'Resume checkpoint: {output / "last.pt"}', flush=True)
            return returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
