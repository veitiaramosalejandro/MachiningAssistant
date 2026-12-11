"""Run independent RTSP model workers concurrently, with one directory per stream."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import queue
import re
import signal
import subprocess
import sys
import threading
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rtsp_audio import safe_url


WORKER_SCRIPT = PROJECT_ROOT / 'Integration' / 'rtsp_infer.py'
SHUTDOWN_GRACE_SECONDS = 10.0
TERMINATE_GRACE_SECONDS = 2.0


def _resolve_path(value, base):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def load_streams(urls=None, config=None, *, model=None, checkpoint=None,
                 task='classification', model_plugins=None):
    """Resolve per-stream model settings and paths before starting any worker.

    A config's paths are relative to that file. CLI defaults and plugins are
    relative to the caller's working directory, even when a config is used.
    Plugins are passed to workers; the supervisor never imports model code.
    """
    config_plugins = []
    base = Path.cwd()
    if config is not None:
        config = Path(config).expanduser().resolve()
        base = config.parent
        with config.open(encoding='utf-8') as reader:
            payload = json.load(reader)
        streams = payload.get('streams') if isinstance(payload, dict) else None
        if not isinstance(streams, list) or not streams:
            raise ValueError('Config must contain a nonempty "streams" list')
        config_plugins = payload.get('plugins', [])
        if (not isinstance(config_plugins, list)
                or any(not isinstance(path, str) or not path.strip() for path in config_plugins)):
            raise ValueError('Config "plugins" must be a list of plugin file paths')
    else:
        streams = [{'name': f'stream_{index:02d}', 'url': url}
                   for index, url in enumerate(urls or [], 1)]
        if not streams:
            raise ValueError('Supply at least one --url or a --config file')
    plugins = []
    for value, parent in ([(value, base) for value in config_plugins]
                          + [(value, Path.cwd()) for value in model_plugins or []]):
        path = _resolve_path(value, parent)
        if not path.is_file():
            raise ValueError(f'Model plugin file not found: {path}')
        if path not in plugins:
            plugins.append(path)
    default_checkpoint = _resolve_path(checkpoint, Path.cwd()) if checkpoint is not None else None
    names = set()
    result = []
    for index, item in enumerate(streams, 1):
        if not isinstance(item, dict):
            raise ValueError(f'Stream {index} must have name and url fields')
        name, url = item.get('name'), item.get('url')
        if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', name):
            raise ValueError(f'Stream {index} name must use only English letters, numbers, _ or -')
        if name.casefold() in names:
            raise ValueError(f'Duplicate stream name: {name} (names are case-insensitive)')
        if (not isinstance(url, str) or any(char in url for char in '\r\n')
                or safe_url(url) == '<invalid RTSP URL>'):
            raise ValueError(f'Stream {name} needs an rtsp:// or rtsps:// URL with a host')
        selected_model = item.get('model', model)
        if not isinstance(selected_model, str) or not selected_model.strip():
            raise ValueError(f'Stream {name} needs a model in its config or --model')
        selected_model = selected_model.strip().lower()
        selected_task = item.get('task', task)
        if selected_task not in ('classification', 'reconstruction'):
            raise ValueError(f'Stream {name} task must be classification or reconstruction')
        selected_checkpoint = default_checkpoint
        if 'checkpoint' in item:
            value = item['checkpoint']
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f'Stream {name} checkpoint must be a file path')
            selected_checkpoint = _resolve_path(value, base)
        if selected_checkpoint is None:
            raise ValueError(f'Stream {name} needs a checkpoint in its config or --checkpoint')
        if not selected_checkpoint.is_file():
            raise ValueError(f'Stream {name} checkpoint file not found: {selected_checkpoint}')
        names.add(name.casefold())
        result.append({'name': name, 'url': url, 'model': selected_model,
                       'task': selected_task, 'checkpoint': selected_checkpoint,
                       'model_plugins': plugins})
    return result


def _redact(message, streams):
    text = str(message)
    for stream in streams:
        text = text.replace(stream['url'], safe_url(stream['url']))
    return re.sub(r'rtsps?://[^\s<>"\']+', lambda match: safe_url(match.group()), text)


def _read_output(record, messages):
    try:
        for line in record['process'].stdout:
            messages.put((record['name'], line.rstrip('\r\n')))
    finally:
        record['process'].stdout.close()


def _relay(messages, streams, wait=0.0):
    """Keep printing in the supervisor thread so prefixes cannot interleave."""
    try:
        name, line = messages.get(timeout=wait)
    except queue.Empty:
        return
    print(f'[{name}] {_redact(line, streams)}', flush=True)
    for _ in range(999):
        try:
            name, line = messages.get_nowait()
        except queue.Empty:
            break
        print(f'[{name}] {_redact(line, streams)}', flush=True)


def _signal_group(record, signum):
    process = record.get('process')
    if process is None or process.poll() is not None:
        return
    if os.name == 'nt':
        try:
            if signum == signal.SIGINT:
                process.send_signal(getattr(signal, 'CTRL_BREAK_EVENT', signal.SIGTERM))
            else:
                process.terminate()
        except (ProcessLookupError, OSError):
            pass
        return
    try:
        # Each worker starts its own session. FFmpeg inherits that worker's group.
        os.killpg(process.pid, signum)
    except ProcessLookupError:
        pass


def _force_stop(record):
    """Stop a worker and its descendants on both POSIX and Windows."""
    process = record.get('process')
    if process is None or process.poll() is not None:
        return
    if os.name == 'nt':
        try:
            subprocess.run(
                ['taskkill', '/PID', str(process.pid), '/T', '/F'],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            try:
                process.kill()
            except ProcessLookupError:
                pass
        return
    _signal_group(record, signal.SIGKILL)


def _running(records):
    return [record for record in records
            if record.get('process') is not None and record['process'].poll() is None]


def _wait_until(records, messages, streams, seconds):
    deadline = time.monotonic() + seconds
    while _running(records) and time.monotonic() < deadline:
        _relay(messages, streams, wait=min(0.1, max(0.0, deadline - time.monotonic())))


def _stop_workers(records, messages, streams):
    for record in records:
        _signal_group(record, signal.SIGINT)
    _wait_until(records, messages, streams, SHUTDOWN_GRACE_SECONDS)
    if _running(records):
        for record in records:
            _signal_group(record, signal.SIGTERM)
        _wait_until(records, messages, streams, TERMINATE_GRACE_SECONDS)
    # Also remove descendants of a worker that exited before its FFmpeg did.
    for record in records:
        _force_stop(record)
    for record in records:
        if record.get('process') is not None:
            record['process'].wait()


def _command(args, stream, output):
    command = [sys.executable, '-u', str(WORKER_SCRIPT), '--url', stream['url'],
               '--model', stream['model'], '--task', stream['task'],
               '--checkpoint', str(stream['checkpoint']), '--output-dir', str(output),
               '--device', args.device, '--threads', str(args.threads),
               '--chunk-ms', str(args.chunk_ms), '--timeout', str(args.timeout),
               '--ffmpeg', args.ffmpeg]
    if args.duration is not None:
        command.extend(['--duration', str(args.duration)])
    for plugin in stream['model_plugins']:
        command.extend(['--model-plugin', str(plugin)])
    return command


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument('--url', action='append', help='Repeat this option for each RTSP stream')
    sources.add_argument('--config', type=Path, help='JSON file with a list of named streams')
    parser.add_argument('--model', type=lambda value: value.strip().lower(),
                        help='Default model name; a stream config can override it')
    parser.add_argument('--task', choices=('classification', 'reconstruction'), default='classification')
    parser.add_argument('--checkpoint', type=Path, help='Default checkpoint; a stream config can override it')
    parser.add_argument('--model-plugin', type=Path, action='append', dest='model_plugins', default=[],
                        help='Model registration plugin; repeat to load multiple plugins in each worker')
    parser.add_argument('--output-dir', type=Path, required=True, help='New or empty session directory')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--threads', type=int, default=1, help='CPU threads per worker')
    parser.add_argument('--chunk-ms', type=float, default=20.0)
    parser.add_argument('--timeout', type=float, default=10.0)
    parser.add_argument('--ffmpeg', default='ffmpeg')
    parser.add_argument('--duration', type=float, help='Decoded audio seconds per stream; omit for continuous operation')
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error('--threads must be positive')
    for name in ('chunk_ms', 'timeout', 'duration'):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error(f'--{name.replace("_", "-")} must be a finite positive number')
    args.checkpoint = args.checkpoint.expanduser().resolve() if args.checkpoint is not None else None
    try:
        streams = load_streams(args.url, args.config, model=args.model, checkpoint=args.checkpoint,
                               task=args.task, model_plugins=args.model_plugins)
    except (OSError, ValueError) as exc:
        # JSON parse failures describe position, not source contents or credentials.
        parser.error(str(exc))
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        parser.error('--output-dir must be new or empty; existing files will not be overwritten')
    output_dir.mkdir(parents=True, exist_ok=True)
    messages = queue.Queue()
    stopped = threading.Event()
    records = [{**stream, 'output_dir': output_dir / stream['name'], 'process': None,
                'thread': None, 'launch_error': None} for stream in streams]
    started = time.perf_counter()
    previous_handler = signal.signal(signal.SIGINT, lambda signum, frame: stopped.set())
    try:
        for record in records:
            if stopped.is_set():
                break
            print(f"[{record['name']}] Connecting to {safe_url(record['url'])}", flush=True)
            try:
                record['process'] = subprocess.Popen(
                    _command(args, record, record['output_dir']), cwd=PROJECT_ROOT,
                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding='utf-8', errors='replace', bufsize=1,
                    start_new_session=True,
                )
            except OSError as exc:
                record['launch_error'] = _redact(exc, streams)
                print(f"[{record['name']}] Could not start worker: {record['launch_error']}", flush=True)
                continue
            record['thread'] = threading.Thread(target=_read_output, args=(record, messages), daemon=True)
            record['thread'].start()
        while _running(records) and not stopped.is_set():
            _relay(messages, streams, wait=0.1)
    except KeyboardInterrupt:
        stopped.set()
    finally:
        if stopped.is_set():
            print('Stopping all streams and saving their audio and reports...', flush=True)
            _stop_workers(records, messages, streams)
        else:
            # A crashed worker can leave FFmpeg behind even after its own exit.
            for record in records:
                _force_stop(record)
        for record in records:
            if record['thread'] is not None:
                record['thread'].join(timeout=2.0)
        while not messages.empty():
            _relay(messages, streams)
        signal.signal(signal.SIGINT, previous_handler)

    summaries = []
    failed = False
    for record in records:
        process = record['process']
        code = process.returncode if process is not None else None
        report_file = record['output_dir'] / 'report.json'
        error = record['launch_error']
        reason = 'not_started' if process is None else 'report_missing'
        if error is not None:
            reason = 'launch_error'
        child_report = {}
        if report_file.is_file():
            try:
                child_report = json.loads(report_file.read_text(encoding='utf-8'))
                if not isinstance(child_report, dict):
                    raise ValueError('Worker report is not a JSON object')
                reason = child_report.get('stop_reason', 'unknown')
                error = child_report.get('error')
            except (OSError, ValueError):
                reason, error = 'invalid_report', 'Could not read the worker report'
        if code != 0 or reason in ('error', 'launch_error', 'report_missing', 'invalid_report'):
            failed = True
        summaries.append({
            'name': record['name'], 'source_url': safe_url(record['url']),
            'model': record['model'], 'task': record['task'],
            'checkpoint_file': str(record['checkpoint']),
            'model_plugins': [str(path) for path in record['model_plugins']],
            'output_dir': str(record['output_dir']), 'report_file': str(report_file),
            'exit_code': code, 'stop_reason': reason,
            'error': _redact(error, streams) if error is not None else None,
            'audio_file': str(record['output_dir'] / 'audio.wav')
                if (record['output_dir'] / 'audio.wav').is_file() else None,
            'output_file': str(record['output_dir'] / 'responses.jsonl'),
        })
    exit_code = 130 if stopped.is_set() else (1 if failed else 0)
    session = {
        'input_mode': 'rtsp_multi',
        'defaults': {'model': args.model, 'task': args.task,
                     'checkpoint_file': str(args.checkpoint) if args.checkpoint is not None else None},
        'model_plugins': [str(path) for path in streams[0]['model_plugins']],
        'stream_count': len(streams),
        'stop_reason': 'interrupted' if stopped.is_set() else 'completed',
        'exit_code': exit_code, 'wall_time_seconds': time.perf_counter() - started,
        'streams': summaries,
    }
    session_file = output_dir / 'session_report.json'
    session_file.write_text(json.dumps(session, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Session report: {session_file}', flush=True)
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())
