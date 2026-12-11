"""Decode an RTSP audio stream into raw stereo PCM16 chunks with FFmpeg.

This is a transport adapter only. Models retain their saved normalization and
windowing; samples returned here are integer PCM counts, not [-1, 1] floats.
"""
from __future__ import annotations

import math
import os
import re
import queue
import subprocess
import threading
import time
from urllib.parse import parse_qsl, unquote, urlsplit, urlunsplit

import numpy as np


class RTSPAudioError(RuntimeError):
    """The stream could not supply decoded audio."""


def safe_url(url):
    """Return a log-friendly URL without credentials, query values or fragments."""
    try:
        parsed = urlsplit(url)
        host = parsed.hostname
        if parsed.scheme.lower() not in ('rtsp', 'rtsps') or not host:
            return '<invalid RTSP URL>'
        authority = f'[{host}]' if ':' in host else host
        if parsed.port is not None:
            authority += f':{parsed.port}'
        if parsed.username is not None or parsed.password is not None:
            authority = '[redacted]@' + authority
        return urlunsplit((parsed.scheme, authority, parsed.path,
                           '[redacted]' if parsed.query else '', ''))
    except (TypeError, ValueError):
        return '<invalid RTSP URL>'


class RTSPAudioSource:
    """Use ``with RTSPAudioSource(url) as source: for pcm in source: ...``.

    ``timeout`` is the maximum wait for new decoded PCM bytes, including the
    initial connection. A clean EOF returns any remaining complete PCM frames.
    Closing the context also stops FFmpeg when iteration ends early.
    """

    def __init__(self, url, sample_rate=44100, channels=2, chunk_ms=20.0,
                 ffmpeg='ffmpeg', timeout=10.0):
        try:
            parsed = urlsplit(url)
            valid = (isinstance(url, str) and not any(c in url for c in '\r\n')
                     and parsed.scheme.lower() in ('rtsp', 'rtsps') and parsed.hostname)
            parsed.port  # Validate a supplied port without including it in errors.
        except (TypeError, ValueError):
            valid = False
        if not valid:
            raise ValueError('Expected an rtsp:// or rtsps:// URL with a host')
        if not isinstance(sample_rate, int) or sample_rate <= 0:
            raise ValueError('sample_rate must be a positive integer')
        if channels != 2:
            raise ValueError('The model adapter requires two audio channels')
        if not math.isfinite(chunk_ms) or chunk_ms <= 0:
            raise ValueError('chunk_ms must be finite and positive')
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('timeout must be finite and positive')
        self.chunk_frames = round(sample_rate*chunk_ms/1000)
        if self.chunk_frames < 1:
            raise ValueError('chunk_ms must cover at least one PCM frame')
        self.url = url
        self.sample_rate = sample_rate
        self.channels = channels
        self.timeout = timeout
        self.ffmpeg = os.fspath(ffmpeg)
        self._frame_bytes = channels*2
        self._chunk_bytes = self.chunk_frames*self._frame_bytes
        self._process = None
        self._stderr_thread = None
        self._stdout_thread = None
        self._stdout_queue = queue.Queue()
        self._stderr = bytearray()
        self._buffer = bytearray()
        self._received_bytes = 0
        self._eof = False
        self._closed = False

    def _command(self):
        return [self.ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin',
                '-rtsp_transport', 'tcp', '-timeout', str(max(1, round(self.timeout*1_000_000))),
                '-i', self.url, '-map', '0:a:0', '-vn', '-c:a', 'pcm_s16le',
                '-ar', str(self.sample_rate), '-ac', str(self.channels), '-f', 's16le', 'pipe:1']

    def _drain_stderr(self):
        while True:
            data = self._process.stderr.read(4096)
            if not data:
                return
            self._stderr.extend(data)
            del self._stderr[:-16384]

    def _drain_stdout(self):
        """Read FFmpeg stdout in a worker thread.

        ``select.select`` cannot wait on anonymous Windows pipes.  Keeping
        the blocking pipe read outside the consumer thread makes the same
        adapter work on Windows and POSIX while preserving the public timeout
        contract in ``_read_chunk``.
        """
        try:
            while True:
                data = self._process.stdout.read(4096)
                if not data:
                    break
                self._stdout_queue.put(data)
        finally:
            self._stdout_queue.put(None)

    def _diagnostic(self):
        message = bytes(self._stderr).decode('utf-8', errors='replace').strip()
        message = message.replace(self.url, safe_url(self.url))
        message = re.sub(r'rtsps?://[^\s<>"\']+', lambda match: safe_url(match.group()), message)
        parsed = urlsplit(self.url)
        secrets = [parsed.password or ''] + [value for _, value in parse_qsl(parsed.query)]
        for secret in secrets:
            for value in (secret, unquote(secret)):
                if value:
                    message = message.replace(value, '[redacted]')
        return message

    def _fail(self, message):
        self.close()
        diagnostic = self._diagnostic()
        detail = f'\nFFmpeg: {diagnostic}' if diagnostic else ''
        raise RTSPAudioError(f'{message} ({safe_url(self.url)}){detail}')

    def __enter__(self):
        if self._process is not None or self._closed:
            raise RuntimeError('Create a new RTSPAudioSource for each connection')
        try:
            self._process = subprocess.Popen(self._command(), stdin=subprocess.DEVNULL,
                                             stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                             bufsize=0)
        except FileNotFoundError:
            raise RTSPAudioError('FFmpeg was not found; install it or supply its executable path') from None
        except OSError:
            raise RTSPAudioError('FFmpeg could not be started; check its path and executable permission') from None
        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stderr_thread.start()
        self._stdout_thread = threading.Thread(target=self._drain_stdout, daemon=True)
        self._stdout_thread.start()
        return self

    def __iter__(self):
        return self

    def __next__(self):
        if self._closed:
            raise StopIteration
        if self._process is None:
            raise RuntimeError('Open RTSPAudioSource with a with statement before reading')
        try:
            return self._read_chunk()
        except BaseException:
            self.close()
            raise

    def _read_chunk(self):
        deadline = time.monotonic()+self.timeout
        while len(self._buffer) < self._chunk_bytes and not self._eof:
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                self._fail(f'No decoded RTSP audio arrived for {self.timeout:g} seconds')
            try:
                data = self._stdout_queue.get(timeout=remaining)
            except queue.Empty:
                self._fail(f'No decoded RTSP audio arrived for {self.timeout:g} seconds')
            if data is None:
                self._eof = True
                break
            self._buffer.extend(data)
            self._received_bytes += len(data)
            deadline = time.monotonic()+self.timeout
        if self._eof:
            try:
                code = self._process.wait(timeout=self.timeout)
            except subprocess.TimeoutExpired:
                self._fail('FFmpeg closed its audio output but did not exit')
            self._stderr_thread.join(timeout=1)
            if code:
                self._fail(f'FFmpeg could not read RTSP audio or the connection ended (exit {code})')
            if not self._received_bytes:
                self._fail('The RTSP connection ended without an audio track or decoded samples')
            if len(self._buffer) % self._frame_bytes:
                self._fail('FFmpeg audio ended with an incomplete PCM frame')
        if not self._buffer:
            self.close()
            raise StopIteration
        count = min(len(self._buffer), self._chunk_bytes)
        payload = bytes(self._buffer[:count])
        del self._buffer[:count]
        return np.frombuffer(payload, dtype='<i2').reshape(-1, self.channels).copy()

    def close(self):
        if self._closed:
            return
        self._closed = True
        process = self._process
        if process is None:
            return
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=1)
        if self._stdout_thread is not None:
            self._stdout_thread.join(timeout=1)
        process.stdout.close()
        process.stderr.close()

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
