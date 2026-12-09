"""Check built-in dispatch and actual local plugin use without training or RTSP."""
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
import model_registry as registry
from classification_streaming import StreamingClassifier
from Integration import rtsp_infer as runner


PLUGIN = '''
import json
from pathlib import Path
import numpy as np
from classification_streaming import StreamingClassifier
from model_registry import ModelRuntime

class ThresholdEngine:
    sample_rate = 44100
    valid_frames = 4
    class_names = ['negative', 'positive']

    def __init__(self, checkpoint, task, device):
        self.factory_args = (checkpoint, task, device)
        self.device = device
        self.threshold = json.loads(Path(checkpoint).read_text())['threshold']

    def predict_pcm(self, pcm, sample_rate):
        assert sample_rate == self.sample_rate and pcm.shape == (4, 2)
        index = int(np.mean(pcm[:, 0]) >= self.threshold)
        scores = {name: float(i == index) for i, name in enumerate(self.class_names)}
        return {'predicted_label': self.class_names[index], 'predicted_class_index': index,
                'confidence': 1.0, 'class_probabilities': scores}

def factory(checkpoint, task, device):
    if task != 'classification':
        raise ValueError('This test plugin supports classification only')
    engine = ThresholdEngine(checkpoint, task, device)
    return ModelRuntime(engine, StreamingClassifier(engine), 'TestThresholdModel', task,
                        metadata={'synthetic_only': True, 'label_semantics': 'Plugin fixture'})

def register_models(register_model):
    register_model('tiny_threshold', factory)
'''


@pytest.fixture
def plugin_files(tmp_path):
    plugin = tmp_path / 'threshold_plugin.py'
    plugin.write_text(PLUGIN)
    checkpoint = tmp_path / 'threshold.json'
    checkpoint.write_text(json.dumps({'threshold': 1000.0}))
    return plugin, checkpoint


@pytest.mark.parametrize('model,family', [('cnn', 'CNN1D-VAE'), ('lstm', 'LSTM-VAE')])
def test_builtin_classification_dispatches_matching_model_and_checkpoint(monkeypatch, tmp_path, model, family):
    checkpoint = tmp_path / 'selected.pt'
    checkpoint.write_bytes(b'loader is injected')
    engine = SimpleNamespace(sample_rate=44100, valid_frames=220500, device='cpu',
                             class_names=['fixture'])
    calls = []

    def load(selected_model, selected_checkpoint, device):
        calls.append((selected_model, selected_checkpoint, device))
        return engine

    monkeypatch.setattr(registry, 'load_classifier', load)
    runtime = registry.load_runtime(model, checkpoint, 'classification', device='cpu')
    assert calls == [(model, checkpoint.resolve(), 'cpu')]
    assert runtime.engine is engine and runtime.streamer.predictor is engine
    assert isinstance(runtime.streamer, StreamingClassifier)
    assert runtime.model_family == family and runtime.task == 'classification'
    assert runtime.window_frames == 220500


def test_builtin_reconstruction_retains_existing_engine_and_window(monkeypatch, tmp_path):
    checkpoint = tmp_path / 'reconstruction.pt'
    checkpoint.write_bytes(b'loader is injected')
    engine = SimpleNamespace(config=SimpleNamespace(sequence_length=2048), device='cpu')
    streamer = SimpleNamespace(push=lambda *_args, **_kwargs: [], processed_frames=0, pending_frames=0)
    calls = []

    def load(model, path, device):
        calls.append((model, path, device))
        return engine, streamer

    monkeypatch.setattr(registry, 'load_reconstruction', load)
    runtime = registry.load_runtime('cnn', checkpoint, 'reconstruction', device='cpu')
    assert calls == [('cnn', checkpoint.resolve(), 'cpu')]
    assert runtime.engine is engine and runtime.streamer is streamer
    assert runtime.model_family == 'CNN1D-VAE' and runtime.window_frames == 2048


def test_local_plugin_registers_a_new_model_and_loads_fresh_instances(plugin_files):
    plugin, checkpoint = plugin_files
    plugin.write_text(PLUGIN.replace("'tiny_threshold', factory", "'Tiny_Threshold', factory"))
    first = registry.load_runtime('tiny_threshold', checkpoint, 'classification', device='cpu', plugins=[plugin])
    second = registry.load_runtime('TINY_THRESHOLD', checkpoint, 'classification', device='cpu', plugins=[plugin])
    assert first.engine is not second.engine
    assert first.engine.factory_args == (checkpoint.resolve(), 'classification', 'cpu')
    assert first.model_family == 'TestThresholdModel' and first.window_frames == 4
    assert first.class_names == ['negative', 'positive']
    row, = first.streamer.push(np.array([[12000, -23456]] * 4, dtype=np.int16), sample_rate=44100)
    assert row['predicted_label'] == 'positive'
    assert row['start_frame'] == 0 and row['end_frame'] == 4
    assert second.streamer.processed_frames == 0


def test_duplicate_plugin_registration_fails_without_leaking_into_next_load(plugin_files, tmp_path):
    plugin, checkpoint = plugin_files
    conflicting = tmp_path / 'duplicate_plugin.py'
    conflicting.write_text(
        'def register_models(register_model):\n'
        '    register_model("leaked_model", lambda *args: None)\n'
        '    register_model("CNN", lambda *args: None)\n')
    with pytest.raises(ValueError, match='already registered.*cnn'):
        registry.load_runtime('leaked_model', checkpoint, 'classification', plugins=[conflicting])
    with pytest.raises(ValueError, match='Unknown model id.*leaked_model'):
        registry.load_runtime('leaked_model', checkpoint, 'classification')
    fresh = registry.load_runtime('tiny_threshold', checkpoint, 'classification', device='cpu', plugins=[plugin])
    assert fresh.model_family == 'TestThresholdModel'


def test_plugin_runs_through_audio_recording_and_result_pipeline(plugin_files, tmp_path, monkeypatch):
    plugin, checkpoint = plugin_files
    pcm = np.array([[32767, -32768], [12000, -12000], [20000, -20000],
                    [1, -1], [-30000, 30000], [9, -9]], dtype=np.int16)
    sources = []

    class Source:
        def __init__(self, url, **options):
            assert options['sample_rate'] == 44100 and options['channels'] == 2
            self.closed = False
            sources.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.closed = True

        def __iter__(self):
            yield pcm[:3]
            yield pcm[3:]

    monkeypatch.setattr(runner, 'RTSPAudioSource', Source)
    output = tmp_path / 'plugin_run'
    previous_threads = torch.get_num_threads()
    try:
        code = runner.main(['--url', 'rtsp://example.invalid/audio',
                            '--model', 'tiny_threshold', '--task', 'classification',
                            '--checkpoint', str(checkpoint), '--model-plugin', str(plugin),
                            '--output-dir', str(output), '--device', 'cpu'])
    finally:
        torch.set_num_threads(previous_threads)
    assert code == 0 and sources[0].closed
    report = json.loads((output / 'report.json').read_text())
    rows = [json.loads(line) for line in (output / 'responses.jsonl').read_text().splitlines()]
    assert report['model_id'] == 'tiny_threshold'
    assert report['model_family'] == rows[0]['model_family'] == 'TestThresholdModel'
    assert report['window_frames'] == report['processed_frames'] == 4
    assert report['input_frames'] == report['saved_audio_frames'] == 6
    assert report['trailing_frames'] == 2 and report['synthetic_only'] is True
    assert len(rows) == 1 and rows[0]['predicted_label'] == 'positive'
    with wave.open(str(output / 'audio.wav'), 'rb') as recording:
        assert recording.getnframes() == 6 and recording.getframerate() == 44100
        recorded = np.frombuffer(recording.readframes(6), dtype='<i2').reshape(-1, 2)
    np.testing.assert_array_equal(recorded, pcm)
