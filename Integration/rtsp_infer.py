"""Receive a user-supplied RTSP audio stream and run existing saved models.

FFmpeg provides 44.1 kHz stereo PCM16 counts. Each run saves these model-input
samples as audio.wav; existing model interfaces own windowing and normalization.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import json
import math
from pathlib import Path
import re
import sys
import time
import wave

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from classification_streaming import StreamingClassifier
from fourclass_prediction import print_quality_result
from model_registry import ModelRuntime, load_classifier, load_reconstruction, load_runtime
from rtsp_audio import RTSPAudioSource, safe_url


SAMPLE_RATE = 44100
CHANNELS = 2


def _safe_error(error, url):
    message = str(error)
    if url:
        message = message.replace(url, safe_url(url))
    return re.sub(r'rtsps?://[^\s\"\'<>]+', lambda match: safe_url(match.group()), message)


def _print_result(result, task):
    if task == 'classification':
        print_quality_result(result, result['start_s'], result['end_s'])
    else:
        interval = f"[{result['start_s']:.3f}, {result['end_s']:.3f}) s"
        print(f"{interval} reconstruction MSE={result['reconstruction_mse_standardized']:.6g}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--url', required=True, help='RTSP or RTSPS audio address')
    parser.add_argument('--model', required=True, help='Registered model id (built-ins: cnn, lstm)')
    parser.add_argument('--model-plugin', type=Path, action='append', default=[],
                        help='Local .py model plugin; repeat to load several plugins')
    parser.add_argument('--task', choices=('classification', 'reconstruction'), default='classification')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True,
                        help='New or empty directory for audio.wav, responses.jsonl and report.json')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--chunk-ms', type=float, default=20.0)
    parser.add_argument('--timeout', type=float, default=10.0,
                        help='Connection/no-audio timeout in seconds')
    parser.add_argument('--ffmpeg', default='ffmpeg', help='FFmpeg executable name or path')
    parser.add_argument('--duration', type=float,
                        help='Stop after this many decoded audio seconds; omit to run until Ctrl+C')
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error('--threads must be positive')
    for name in ('chunk_ms', 'timeout', 'duration'):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error(f'--{name.replace("_", "-")} must be a finite positive number')
    target_frames = round(args.duration * SAMPLE_RATE) if args.duration is not None else None
    if target_frames is not None and target_frames < 1:
        parser.error('--duration must cover at least one audio frame')
    checkpoint = args.checkpoint.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not checkpoint.is_file():
        parser.error(f'Checkpoint file not found: {checkpoint}')
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        parser.error('--output-dir must be new or empty; existing files will not be overwritten')
    output_dir.mkdir(parents=True, exist_ok=True)
    response_file = output_dir / 'responses.jsonl'
    report_file = output_dir / 'report.json'
    audio_file = output_dir / 'audio.wav'
    torch.set_num_threads(args.threads)
    started = time.perf_counter()
    runtime = engine = streamer = None
    model_family = args.model
    window_frames = None
    input_frames = received_chunks = emitted_windows = 0
    saved_audio_frames = 0
    confidence_sum = mse_sum = 0.0
    counts = Counter()
    reason = 'eof'
    failure = None
    exit_code = 0
    load_seconds = None
    print(f'RTSP: {safe_url(args.url)}', flush=True)
    print(f'Checkpoint: {checkpoint}', flush=True)
    try:
        runtime = load_runtime(args.model, checkpoint, args.task, device=args.device,
                               plugins=args.model_plugin)
        engine, streamer = runtime.engine, runtime.streamer
        model_family, window_frames = runtime.model_family, runtime.window_frames
        if args.task == 'classification':
            counts.update({name: 0 for name in runtime.class_names})
        load_seconds = time.perf_counter() - started
        print(f'Device: {runtime.device}; window: {window_frames / SAMPLE_RATE:.6g} s', flush=True)
        print('Receiving audio; press Ctrl+C to stop and save the audio and report.', flush=True)
        with response_file.open('x', encoding='utf-8') as writer, ExitStack() as audio_files:
            recording = None
            with RTSPAudioSource(args.url, sample_rate=SAMPLE_RATE, channels=CHANNELS,
                                 chunk_ms=args.chunk_ms, ffmpeg=args.ffmpeg, timeout=args.timeout) as source:
                for pcm in source:
                    if target_frames is not None:
                        pcm = pcm[:target_frames - input_frames]
                    if not len(pcm):
                        reason = 'duration'
                        break
                    if recording is None:
                        audio_stream = audio_files.enter_context(audio_file.open('xb'))
                        recording = audio_files.enter_context(wave.open(audio_stream, 'wb'))
                        recording.setnchannels(CHANNELS)
                        recording.setsampwidth(2)
                        recording.setframerate(SAMPLE_RATE)
                    # Keep the exact pre-normalization PCM, including partial model windows.
                    recording.writeframes(pcm.astype('<i2', copy=False).tobytes(order='C'))
                    audio_stream.flush()
                    if saved_audio_frames == 0:
                        print(f'Recording model input: {audio_file}', flush=True)
                    saved_audio_frames += len(pcm)
                    received_chunks += 1
                    input_frames += len(pcm)
                    results = streamer.push(pcm, sample_rate=SAMPLE_RATE)
                    for result in results:
                        row = {**result, 'sequence_number': emitted_windows,
                               'task': args.task, 'model_id': args.model, 'model_family': model_family,
                               'input_mode': 'rtsp', 'device': runtime.device,
                               'source_available_through_frame': input_frames,
                               'source_available_through_s': input_frames / SAMPLE_RATE,
                               'emitted_after_start_s': time.perf_counter() - started}
                        writer.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                        writer.flush()
                        emitted_windows += 1
                        if args.task == 'classification':
                            counts[result['predicted_label']] += 1
                            confidence_sum += result['confidence']
                        else:
                            mse_sum += result['reconstruction_mse_standardized']
                        _print_result(row, args.task)
                    if target_frames is not None and input_frames >= target_frames:
                        reason = 'duration'
                        break
        if not input_frames:
            raise RuntimeError('The RTSP source ended without producing audio frames')
    except KeyboardInterrupt:
        reason = 'interrupted'
        print('\nStopped by user.', flush=True)
    except Exception as exc:
        reason, exit_code = 'error', 1
        failure = _safe_error(exc, args.url)
        print(f'RTSP inference failed: {failure}', file=sys.stderr, flush=True)
    finally:
        processed_frames = streamer.processed_frames if streamer is not None else 0
        pending_frames = streamer.pending_frames if streamer is not None else 0
        report = {
            'input_mode': 'rtsp', 'transport': 'RTSP over TCP via FFmpeg',
            'source_url': safe_url(args.url), 'task': args.task,
            'model_id': args.model, 'model_family': model_family, 'checkpoint_file': str(checkpoint),
            'model_plugins': [str(path.expanduser().resolve()) for path in args.model_plugin],
            'device': runtime.device if runtime is not None else None,
            'sample_rate_hz': SAMPLE_RATE, 'channels': CHANNELS,
            'encoding': 's16le_interleaved', 'pcm_units': 'signed PCM16 counts',
            'normalizer_refitted': False, 'raw_audio_saved': saved_audio_frames > 0,
            'audio_file': str(audio_file) if saved_audio_frames > 0 else None,
            'saved_audio_frames': saved_audio_frames,
            'saved_audio_duration_s': saved_audio_frames / SAMPLE_RATE,
            'saved_audio_format': 'WAV PCM16LE, 44100 Hz, stereo',
            'saved_audio_stage': 'decoded and resampled model input, before checkpoint normalization',
            'requested_duration_s': args.duration, 'requested_chunk_ms': args.chunk_ms,
            'input_frames': input_frames, 'input_duration_s': input_frames / SAMPLE_RATE,
            'received_chunks': received_chunks, 'processed_frames': processed_frames,
            'processed_signal_duration_s': processed_frames / SAMPLE_RATE,
            'trailing_frames': pending_frames, 'trailing_duration_s': pending_frames / SAMPLE_RATE,
            'emitted_windows': emitted_windows, 'window_frames': window_frames,
            'window_duration_s': window_frames / SAMPLE_RATE if window_frames is not None else None,
            'tail_policy': 'incomplete windows are not padded or inferred',
            'stop_reason': reason, 'error': failure, 'model_load_seconds': load_seconds,
            'wall_time_seconds': time.perf_counter() - started,
            'output_file': str(response_file), 'session_finished': True,
        }
        if runtime is not None and args.task == 'classification':
            label_metadata = dict(getattr(engine, 'label_metadata', {}))
            label_metadata.update({key: runtime.metadata[key] for key in ('synthetic_only', 'label_semantics')
                                   if key in runtime.metadata})
            report.update(class_names=runtime.class_names, num_classes=len(runtime.class_names),
                          predicted_label_counts=dict(counts), confidence_uncalibrated=True,
                          mean_confidence=confidence_sum / emitted_windows if emitted_windows else None,
                          **label_metadata)
        elif runtime is not None:
            report.update(model_status=runtime.metadata.get('model_status', getattr(engine, 'model_status', None)),
                          validated_for_fault_detection=False,
                          normalizer_provenance=runtime.metadata.get('normalizer_provenance', getattr(engine, 'normalizer_provenance', None)),
                          score_type='reconstruction_mse_standardized',
                          mean_reconstruction_mse_standardized=mse_sum / emitted_windows if emitted_windows else None)
        report_file.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        if saved_audio_frames > 0:
            print(f'Audio: {audio_file}', flush=True)
        else:
            print('No audio samples were saved; check the stream and the error in the report.', flush=True)
        print(f'Results: {response_file}\nReport: {report_file}', flush=True)
        print(f'Finished: {reason}; {emitted_windows} windows; {pending_frames} pending frames.', flush=True)
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())
