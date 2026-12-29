"""Run the multi-stream supervisor with local fake workers, never RTSP sources."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import textwrap
import time

import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from Integration import rtsp_multi as multi


WORKER = r'''
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from urllib.parse import urlsplit

parser = argparse.ArgumentParser()
parser.add_argument('--url')
parser.add_argument('--output-dir', type=Path)
parser.add_argument('--model')
parser.add_argument('--task')
parser.add_argument('--checkpoint')
parser.add_argument('--device')
parser.add_argument('--model-plugin', action='append', default=[])
args, _ = parser.parse_known_args()
out = args.output_dir
out.mkdir(parents=True, exist_ok=True)
options = {'model': args.model, 'task': args.task, 'checkpoint': args.checkpoint,
           'device': args.device, 'model_plugins': args.model_plugin}
(out / 'options.json').write_text(json.dumps(options))
mode = urlsplit(args.url).path.strip('/')
(out / 'worker.pid').write_text(str(os.getpid()))
print('opened ' + args.url, flush=True)
(out / 'ready').write_text('ready')

def finish(reason, code):
    (out / 'report.json').write_text(json.dumps({
        'stop_reason': reason, 'exit_code': code, 'model_id': args.model,
        'model_family': 'Fake-' + args.model, 'task': args.task,
        'checkpoint_file': args.checkpoint}))
    raise SystemExit(code)

if mode == 'barrier':
    deadline = time.monotonic() + 3
    while len(list(out.parent.glob('*/ready'))) < 2:
        if time.monotonic() > deadline:
            finish('barrier_failed', 9)
        time.sleep(.01)
elif mode == 'fail':
    finish('error', 7)
elif mode == 'slow':
    time.sleep(.25)
elif mode == 'interrupt':
    program = """
import os, signal, sys, time
from pathlib import Path
root = Path(sys.argv[1])
def stopped(signum, frame):
    (root / 'grandchild.stopped').write_text(str(signum))
    raise SystemExit(0)
signal.signal(signal.SIGINT, stopped)
signal.signal(signal.SIGTERM, stopped)
(root / 'grandchild.pid').write_text(str(os.getpid()))
(root / 'grandchild.ready').write_text('ready')
time.sleep(15)
"""
    child = subprocess.Popen([sys.executable, '-c', program, str(out)])
    try:
        time.sleep(15)
    except KeyboardInterrupt:
        try:
            child.wait(timeout=2)
        except subprocess.TimeoutExpired:
            child.terminate()
            child.wait(timeout=2)
            finish('grandchild_missed_interrupt', 8)
        finish('interrupted', 0)

(out / 'completed').write_text(out.name)
print('finished ' + out.name, flush=True)
finish('duration', 0)
'''


@pytest.fixture
def run_files(tmp_path, monkeypatch):
    worker = tmp_path / 'fake_worker.py'
    worker.write_text(WORKER)
    checkpoint = tmp_path / 'placeholder.pt'
    checkpoint.write_bytes(b'not loaded')
    output = tmp_path / 'session'
    monkeypatch.setattr(multi, 'WORKER_SCRIPT', worker)
    argv = ['--model', 'cnn', '--checkpoint', str(checkpoint),
            '--output-dir', str(output), '--device', 'cpu']
    return worker, output, argv


def report(output):
    return json.loads((output / 'session_report.json').read_text())


def test_two_url_workers_start_concurrently_and_keep_outputs_separate(run_files, capsys):
    _, output, argv = run_files
    assert multi.main([*argv, '--url', 'rtsp://first.invalid/barrier',
                       '--url', 'rtsp://second.invalid/barrier']) == 0
    summary = report(output)
    assert summary['exit_code'] == 0 and summary['stop_reason'] == 'completed'
    assert [row['name'] for row in summary['streams']] == ['stream_01', 'stream_02']
    for row in summary['streams']:
        folder = output / row['name']
        assert Path(row['output_dir']) == folder.resolve()
        assert Path(row['report_file']) == folder / 'report.json'
        assert row['exit_code'] == 0
        assert (folder / 'completed').read_text() == row['name']
        assert json.loads((folder / 'report.json').read_text())['stop_reason'] == 'duration'
    console = capsys.readouterr().out
    assert '[stream_01] opened' in console and '[stream_02] opened' in console
    assert '[stream_01] finished' in console and '[stream_02] finished' in console


def test_config_names_failure_isolation_and_log_redaction(run_files, tmp_path, capsys):
    _, output, argv = run_files
    config = tmp_path / 'streams.json'
    secret_url = 'rtsp://operator:private-password@failed.invalid/fail?token=private-token'
    config.write_text(json.dumps({'streams': [
        {'name': 'spindle_A', 'url': secret_url},
        {'name': 'spindle_B', 'url': 'rtsp://working.invalid/slow'},
    ]}))
    assert multi.main([*argv, '--config', str(config)]) == 1
    summary = report(output)
    by_name = {row['name']: row for row in summary['streams']}
    assert by_name['spindle_A']['exit_code'] == 7
    assert by_name['spindle_B']['exit_code'] == 0
    assert (output / 'spindle_B' / 'completed').read_text() == 'spindle_B'
    assert not (output / 'spindle_A' / 'completed').exists()
    captured = capsys.readouterr()
    exposed = captured.out + captured.err + (output / 'session_report.json').read_text()
    assert '[spindle_A] opened' in captured.out and '[spindle_B] finished' in captured.out
    assert 'private-password' not in exposed and 'private-token' not in exposed
    assert '[redacted]' in exposed


def test_stream_options_override_defaults_and_config_paths_resolve_from_its_folder(run_files, tmp_path):
    _, output, argv = run_files
    folder = tmp_path / 'config folder'
    (folder / 'weights').mkdir(parents=True)
    (folder / 'plugins').mkdir()
    own_checkpoint = folder / 'weights' / 'custom.pt'
    own_checkpoint.write_bytes(b'not loaded')
    config_plugin = folder / 'plugins' / 'custom_model.py'
    config_plugin.write_text('def register_models(register_model): pass\n')
    cli_plugin = tmp_path / 'cli_model.py'
    cli_plugin.write_text('def register_models(register_model): pass\n')
    config = folder / 'streams.json'
    config.write_text(json.dumps({'plugins': ['plugins/custom_model.py'], 'streams': [
        {'name': 'custom', 'url': 'rtsp://custom.invalid/barrier',
         'model': 'spectral_net', 'task': 'reconstruction', 'checkpoint': 'weights/custom.pt'},
        {'name': 'default', 'url': 'rtsp://default.invalid/barrier'},
    ]}))
    assert multi.main([*argv, '--config', str(config), '--model-plugin', str(cli_plugin)]) == 0
    summary = report(output)
    entries = {row['name']: row for row in summary['streams']}
    expected_plugins = {str(config_plugin.resolve()), str(cli_plugin.resolve())}
    default_checkpoint = argv[argv.index('--checkpoint') + 1]
    for name, model, task, checkpoint in [
        ('custom', 'spectral_net', 'reconstruction', str(own_checkpoint.resolve())),
        ('default', 'cnn', 'classification', default_checkpoint),
    ]:
        options = json.loads((output / name / 'options.json').read_text())
        assert options['model'] == model and options['task'] == task
        assert options['checkpoint'] == checkpoint and options['device'] == 'cpu'
        assert set(options['model_plugins']) == expected_plugins
        row = entries[name]
        assert row['model'] == model and row['task'] == task
        assert row['checkpoint_file'] == checkpoint
        assert set(row['model_plugins']) == expected_plugins
    assert summary['defaults']['model'] == 'cnn'
    assert summary['defaults']['checkpoint_file'] == default_checkpoint


def test_complete_config_runs_without_global_model_or_checkpoint(run_files, tmp_path):
    _, output, _ = run_files
    folder = tmp_path / 'per-stream'
    folder.mkdir()
    for name in ('cnn.pt', 'lstm.pt'):
        (folder / name).write_bytes(b'not loaded')
    config = folder / 'streams.json'
    config.write_text(json.dumps({'streams': [
        {'name': 'one', 'url': 'rtsp://one.invalid/barrier',
         'model': 'cnn', 'checkpoint': 'cnn.pt'},
        {'name': 'two', 'url': 'rtsp://two.invalid/barrier',
         'model': 'lstm', 'task': 'reconstruction', 'checkpoint': 'lstm.pt'},
    ]}))
    assert multi.main(['--config', str(config), '--output-dir', str(output), '--device', 'cpu']) == 0
    summary = report(output)
    assert summary['defaults']['model'] is None
    assert summary['defaults']['checkpoint_file'] is None
    for name, model, task in [('one', 'cnn', 'classification'), ('two', 'lstm', 'reconstruction')]:
        options = json.loads((output / name / 'options.json').read_text())
        assert (options['model'], options['task']) == (model, task)
        assert options['checkpoint'] == str((folder / f'{model}.pt').resolve())
        row = next(item for item in summary['streams'] if item['name'] == name)
        assert (row['model'], row['task'], row['checkpoint_file']) == (
            model, task, str((folder / f'{model}.pt').resolve()))


@pytest.mark.parametrize('names', [('machine_A', 'Machine_A'), ('../outside', 'machine_B')])
def test_conflicting_or_unsafe_config_names_fail_before_workers_start(run_files, tmp_path, names):
    _, output, argv = run_files
    config = tmp_path / 'invalid-streams.json'
    config.write_text(json.dumps({'streams': [
        {'name': name, 'url': 'rtsp://example.invalid/barrier'} for name in names
    ]}))
    with pytest.raises(SystemExit) as error:
        multi.main([*argv, '--config', str(config)])
    assert error.value.code == 2
    assert not output.exists()
    assert not list(tmp_path.rglob('worker.pid'))


def wait_for_files(paths, process, timeout=8):
    deadline = time.monotonic() + timeout
    while not all(path.is_file() for path in paths):
        if process.poll() is not None:
            stdout, stderr = process.communicate()
            pytest.fail(f'Supervisor exited before workers were ready: {stdout}\n{stderr}')
        if time.monotonic() >= deadline:
            pytest.fail('Workers did not reach the ready barrier')
        time.sleep(.02)


@pytest.mark.skipif(os.name != 'posix', reason='POSIX process-group shutdown contract')
def test_interrupt_stops_worker_groups_and_saves_session_report(run_files, tmp_path):
    worker, output, argv = run_files
    wrapper = tmp_path / 'supervisor.py'
    wrapper.write_text(textwrap.dedent(f'''
        from pathlib import Path
        import sys
        sys.path.insert(0, {str(PROJECT)!r})
        from Integration import rtsp_multi as app
        app.WORKER_SCRIPT = Path({str(worker)!r})
        app.SHUTDOWN_GRACE_SECONDS = 3
        app.TERMINATE_GRACE_SECONDS = 1
        raise SystemExit(app.main(sys.argv[1:]))
    '''))
    process = subprocess.Popen(
        [sys.executable, '-u', str(wrapper), *argv,
         '--url', 'rtsp://first.invalid/interrupt', '--url', 'rtsp://second.invalid/interrupt'],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
    )
    try:
        folders = [output / 'stream_01', output / 'stream_02']
        wait_for_files([folder / 'grandchild.ready' for folder in folders], process)
        process.send_signal(signal.SIGINT)
        stdout, stderr = process.communicate(timeout=8)
        assert process.returncode == 130, (stdout, stderr)
        summary = report(output)
        assert summary['stop_reason'] == 'interrupted' and summary['exit_code'] == 130
        assert len(summary['streams']) == 2
        for folder in folders:
            assert (folder / 'grandchild.stopped').read_text() == str(signal.SIGINT)
            assert json.loads((folder / 'report.json').read_text())['stop_reason'] == 'interrupted'
            for pid_file in (folder / 'worker.pid', folder / 'grandchild.pid'):
                with pytest.raises(ProcessLookupError):
                    os.kill(int(pid_file.read_text()), 0)
    finally:
        if process.poll() is None:
            process.kill()
        for pid_file in output.glob('*/grandchild.pid'):
            try:
                os.kill(int(pid_file.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass
        for pid_file in output.glob('*/worker.pid'):
            try:
                os.kill(int(pid_file.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass
        process.communicate(timeout=3)
