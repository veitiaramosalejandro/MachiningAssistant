"""Exercise live inference orchestration without a network or a microphone."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import wave

import numpy as np
import pytest
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from Integration import rtsp_infer as runner
from model_registry import ModelRuntime
from classification_streaming import StreamingClassifier


RATE = 44100
WINDOW = 5 * RATE
URL = 'rtsp://reader:stream-password@example.invalid:8554/audio?token=private-token'


class Predictor:
    sample_rate = RATE
    valid_frames = WINDOW
    class_names = ['quiet', 'changed']
    device = 'cpu'
    label_metadata = {'synthetic_only': True, 'label_semantics': 'Test fixture'}

    def __init__(self):
        self.windows = []

    def predict_pcm(self, pcm, sample_rate):
        assert sample_rate == RATE
        assert pcm.shape == (WINDOW, 2)
        self.windows.append(pcm.copy())
        return {'predicted_label': 'quiet', 'predicted_class_index': 0,
                'confidence': .75, 'class_probabilities': {'quiet': .75, 'changed': .25},
                'confidence_uncalibrated': True, 'normalizer_refitted': False}


@pytest.fixture
def session(tmp_path, monkeypatch):
    checkpoint = tmp_path / 'fixture.pt'
    checkpoint.write_bytes(b'not loaded: predictor is injected')
    output = tmp_path / 'results'
    predictor = Predictor()
    state = SimpleNamespace(events=[], sources=[], loaded=[], predictor=predictor,
                            output=output, checkpoint=checkpoint, after_event=None,
                            enter_error=None)
    previous_threads = torch.get_num_threads()

    def load(model, path, task, device='auto', plugins=()):
        state.loaded.append((model, path, device))
        return ModelRuntime(predictor, StreamingClassifier(predictor), 'CNN1D-VAE', task)

    class Source:
        def __init__(self, url, **options):
            assert url == URL
            assert options['sample_rate'] == RATE and options['channels'] == 2
            self.options = options
            self.closed = False
            state.sources.append(self)

        def __enter__(self):
            if state.enter_error is not None:
                raise state.enter_error
            return self

        def __exit__(self, *exc):
            self.closed = True

        def __iter__(self):
            for index, event in enumerate(state.events):
                if isinstance(event, BaseException):
                    raise event
                yield event
                if state.after_event is not None:
                    state.after_event(index)

    monkeypatch.setattr(runner, 'load_runtime', load)
    monkeypatch.setattr(runner, 'RTSPAudioSource', Source)
    state.argv = ['--url', URL, '--model', 'cnn', '--checkpoint', str(checkpoint),
                  '--output-dir', str(output), '--device', 'cpu']
    yield state
    torch.set_num_threads(previous_threads)


def saved(session):
    report = json.loads((session.output / 'report.json').read_text())
    rows = [json.loads(line) for line in (session.output / 'responses.jsonl').read_text().splitlines()]
    return report, rows


def assert_saved_audio(session, report, expected):
    path = session.output / 'audio.wav'
    assert Path(report['audio_file']) == path.resolve()
    with wave.open(str(path), 'rb') as recording:
        assert (recording.getframerate(), recording.getnchannels(),
                recording.getsampwidth(), recording.getcomptype()) == (RATE, 2, 2, 'NONE')
        assert recording.getnframes() == len(expected)
        payload = recording.readframes(len(expected) + 1)
    actual = np.frombuffer(payload, dtype='<i2').reshape(-1, 2)
    np.testing.assert_array_equal(actual, expected)
    assert report['raw_audio_saved'] is bool(len(expected))
    assert report['saved_audio_frames'] == len(expected)
    assert report['saved_audio_duration_s'] == pytest.approx(len(expected) / RATE)


def signal(frames):
    values = np.empty((frames, 2), dtype=np.int16)
    values[:WINDOW] = [12345, -23456]
    values[WINDOW:] = [-32768, 32767]
    return values


def test_arbitrary_chunks_use_one_model_preserve_counts_and_report_tail(session):
    pcm = signal(2 * WINDOW + 17)
    cuts = [0, 31, WINDOW - 13, WINDOW + 31, len(pcm)]
    session.events = [pcm[a:b] for a, b in zip(cuts, cuts[1:])]
    assert runner.main(session.argv) == 0
    report, rows = saved(session)
    assert session.loaded == [('cnn', session.checkpoint.resolve(), 'cpu')]
    assert len(session.predictor.windows) == 2
    for index, actual in enumerate(session.predictor.windows):
        np.testing.assert_array_equal(actual, pcm[index * WINDOW:(index + 1) * WINDOW])
    assert [row['start_frame'] for row in rows] == [0, WINDOW]
    assert [row['end_frame'] for row in rows] == [WINDOW, 2 * WINDOW]
    assert report['input_frames'] == 2 * WINDOW + 17
    assert report['processed_frames'] == 2 * WINDOW
    assert report['trailing_frames'] == 17
    assert report['emitted_windows'] == 2 and report['stop_reason'] == 'eof'
    assert report['synthetic_only'] is True
    assert report['normalizer_refitted'] is False
    assert_saved_audio(session, report, pcm)
    assert session.sources[0].closed


def test_duration_uses_decoded_frame_count_and_cuts_a_chunk_without_padding(session):
    pcm = signal(2 * WINDOW)
    session.events = [pcm[:10003], pcm[10003:]]
    assert runner.main([*session.argv, '--duration', '5.01']) == 0
    report, rows = saved(session)
    assert report['stop_reason'] == 'duration'
    assert report['input_frames'] == 220941  # 5.01 seconds at 44.1 kHz.
    assert report['processed_frames'] == WINDOW
    assert report['trailing_frames'] == 441
    assert len(rows) == len(session.predictor.windows) == 1
    np.testing.assert_array_equal(session.predictor.windows[0], pcm[:WINDOW])
    assert_saved_audio(session, report, pcm[:220941])
    assert session.sources[0].closed


def test_interrupt_keeps_flushed_prediction_and_closes_audio_source(session):
    session.events = [signal(WINDOW + 17), KeyboardInterrupt()]
    observed = []
    session.after_event = lambda _: observed.append(
        len((session.output / 'responses.jsonl').read_text().splitlines()))
    assert runner.main(session.argv) == 0
    report, rows = saved(session)
    assert observed == [1]  # The response was flushed before the next source read.
    assert report['stop_reason'] == 'interrupted' and report['error'] is None
    assert report['input_frames'] == WINDOW + 17 and report['trailing_frames'] == 17
    assert len(rows) == 1 and session.sources[0].closed
    assert_saved_audio(session, report, session.events[0])


def test_stream_error_keeps_results_and_redacts_credentials_everywhere(session, capsys):
    session.events = [signal(WINDOW + 9), RuntimeError(f'Connection lost: {URL}')]
    assert runner.main(session.argv) == 1
    report, rows = saved(session)
    assert report['stop_reason'] == 'error' and 'Connection lost' in report['error']
    assert report['input_frames'] == WINDOW + 9 and report['trailing_frames'] == 9
    assert len(rows) == 1 and session.sources[0].closed
    assert_saved_audio(session, report, session.events[0])
    captured = capsys.readouterr()
    exposed = captured.out + captured.err
    exposed += (session.output / 'report.json').read_text()
    exposed += (session.output / 'responses.jsonl').read_text()
    assert 'stream-password' not in exposed
    assert 'private-token' not in exposed


def test_nonempty_output_is_preserved_before_loading_or_connecting(session):
    session.output.mkdir()
    existing = session.output / 'responses.jsonl'
    existing.write_text('previous results\n')
    existing_audio = session.output / 'audio.wav'
    existing_audio.write_bytes(b'previous audio')
    with pytest.raises(SystemExit) as error:
        runner.main(session.argv)
    assert error.value.code == 2
    assert existing.read_text() == 'previous results\n'
    assert existing_audio.read_bytes() == b'previous audio'
    assert session.loaded == [] and session.sources == []
    assert not (session.output / 'report.json').exists()


def assert_no_saved_audio(session, report, console):
    assert report['audio_file'] is None and report['raw_audio_saved'] is False
    assert report['saved_audio_frames'] == 0 and report['saved_audio_duration_s'] == 0
    assert not (session.output / 'audio.wav').exists()
    assert 'No audio samples were saved' in console
    assert '\nAudio:' not in console


def test_source_ending_without_audio_is_reported_as_failure(session, capsys):
    assert runner.main(session.argv) == 1
    report, rows = saved(session)
    assert report['stop_reason'] == 'error'
    assert 'without producing audio' in report['error']
    assert report['input_frames'] == report['emitted_windows'] == 0
    assert rows == [] and session.sources[0].closed
    assert_no_saved_audio(session, report, capsys.readouterr().out)


def test_connection_failure_preserves_report_without_creating_empty_audio(session, capsys):
    session.enter_error = ConnectionError('RTSP connection refused')
    assert runner.main(session.argv) == 1
    report, rows = saved(session)
    assert report['stop_reason'] == 'error'
    assert report['error'] == 'RTSP connection refused'
    assert report['input_frames'] == report['emitted_windows'] == 0
    assert rows == [] and session.predictor.windows == []
    assert_no_saved_audio(session, report, capsys.readouterr().out)
