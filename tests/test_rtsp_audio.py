"""Pipe-level RTSP adapter checks using local child processes, without microphones."""
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from numpy.testing import assert_array_equal
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rtsp_audio
from rtsp_audio import RTSPAudioError, RTSPAudioSource, safe_url


URL = 'rtsp://operator:private-pass@127.0.0.1:8554/audio?token=secret-token#secret-fragment'


def fake_ffmpeg(monkeypatch, program):
    """Use actual OS pipes/process cleanup, while replacing only the executable."""
    real_popen = subprocess.Popen
    calls = []
    children = []

    def launch(command, **kwargs):
        calls.append(command)
        process = real_popen([sys.executable, '-u', '-c', program], **kwargs)
        children.append(process)
        return process

    monkeypatch.setattr(rtsp_audio.subprocess, 'Popen', launch)
    return calls, children


def test_fragmented_bytes_are_reassembled_and_complete_tail_is_preserved(monkeypatch):
    expected = np.array([[32767, -32768], [2, -3], [400, -500], [6, -7], [8, -9]], dtype='<i2')
    payload = expected.tobytes()
    calls, children = fake_ffmpeg(monkeypatch, f'''
import os, time
payload = {payload!r}
for start, end in [(0, 1), (1, 3), (3, 5), (5, 11), (11, 16), (16, 20)]:
    os.write(1, payload[start:end])
    time.sleep(.01)
''')
    with RTSPAudioSource(URL, sample_rate=1000, chunk_ms=2, timeout=2) as source:
        chunks = list(source)
    assert [chunk.shape for chunk in chunks] == [(2, 2), (2, 2), (1, 2)]
    assert all(chunk.dtype == np.int16 for chunk in chunks)
    assert_array_equal(np.concatenate(chunks), expected)
    assert children[0].poll() == 0
    assert children[0].stdout.closed and children[0].stderr.closed
    command = calls[0]
    assert command[command.index('-rtsp_transport')+1] == 'tcp'
    assert command[command.index('-i')+1] == URL
    assert command[command.index('-timeout')+1] == '2000000'
    assert command[command.index('-ar')+1] == '1000'
    assert command[command.index('-ac')+1] == '2'
    assert command[command.index('-c:a')+1] == 'pcm_s16le'
    assert command[command.index('-map')+1] == '0:a:0'
    assert command[-2:] == ['s16le', 'pipe:1']


def test_stderr_is_drained_and_connection_errors_hide_credentials(monkeypatch):
    _, children = fake_ffmpeg(monkeypatch, f'''
import os
os.write(2, b'x' * 200000)
os.write(2, {('Cannot open ' + URL + '; token secret-token; password private-pass').encode()!r})
raise SystemExit(7)
''')
    with pytest.raises(RTSPAudioError) as error:
        with RTSPAudioSource(URL, timeout=2) as source:
            next(source)
    message = str(error.value)
    assert 'exit 7' in message and '[redacted]' in message
    assert 'private-pass' not in message and 'secret-token' not in message
    assert 'secret-fragment' not in message and 'operator:' not in message
    assert children[0].poll() == 7


def test_no_data_timeout_terminates_and_reaps_process(monkeypatch):
    _, children = fake_ffmpeg(monkeypatch, 'import time; time.sleep(30)')
    started = time.monotonic()
    with pytest.raises(RTSPAudioError, match='No decoded RTSP audio'):
        with RTSPAudioSource(URL, timeout=.15) as source:
            next(source)
    assert time.monotonic()-started < 3
    assert children[0].poll() is not None
    assert children[0].stdout.closed and children[0].stderr.closed


def test_early_exit_kills_process_that_ignores_terminate(monkeypatch):
    _, children = fake_ffmpeg(monkeypatch, '''
import os, signal, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
os.write(1, bytes([1, 0, 2, 0]))
time.sleep(30)
''')
    with pytest.raises(KeyboardInterrupt):
        with RTSPAudioSource(URL, sample_rate=1000, chunk_ms=1, timeout=2) as source:
            assert_array_equal(next(source), [[1, 2]])
            raise KeyboardInterrupt
    assert children[0].poll() is not None
    assert children[0].stdout.closed and children[0].stderr.closed


@pytest.mark.parametrize('program,match', [
    ('pass', 'without an audio track'),
    ('import os; os.write(1, bytes([1, 2, 3]))', 'incomplete PCM frame'),
    ('import sys; sys.stderr.write("Stream map 0:a:0 matches no streams"); sys.exit(1)', 'matches no streams'),
])
def test_empty_missing_audio_and_truncated_pcm_are_errors(monkeypatch, program, match):
    _, children = fake_ffmpeg(monkeypatch, program)
    with pytest.raises(RTSPAudioError, match=match):
        with RTSPAudioSource(URL, timeout=2) as source:
            list(source)
    assert children[0].poll() is not None


def test_missing_ffmpeg_has_actionable_error(tmp_path):
    with pytest.raises(RTSPAudioError, match='FFmpeg was not found'):
        with RTSPAudioSource(URL, ffmpeg=tmp_path/'missing-ffmpeg'):
            pass


@pytest.mark.parametrize('url', ['http://example.com/audio', 'rtsp:///audio', 'rtsp://host:bad/audio', 'rtsp://host/\nsecret'])
def test_bad_urls_are_rejected_without_echoing_secrets(url):
    with pytest.raises(ValueError, match='URL with a host') as error:
        RTSPAudioSource(url)
    assert url not in str(error.value)


def test_safe_url_removes_credentials_queries_and_fragments():
    assert safe_url(URL) == 'rtsp://[redacted]@127.0.0.1:8554/audio?[redacted]'
    assert safe_url('rtsps://name:pass@[::1]:8554/audio?a=b') == 'rtsps://[redacted]@[::1]:8554/audio?[redacted]'
    assert safe_url('rtsp://[broken') == '<invalid RTSP URL>'
