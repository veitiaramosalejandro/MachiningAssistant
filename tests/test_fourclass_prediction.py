"""Single-WAV classifier loading/inference with tiny synthetic model fixtures."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
import wave

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fourclass_prediction as prediction
from Dataset.Preprocessing import fourclass_data


DEFAULT_NAMES = ['Non-conforming', 'Deficient', 'Conforming', 'Good', 'Excellent']


@dataclass
class TinyConfig:
    sequence_length: int
    input_channels: int = 2
    latent_dim: int = 16


class TinyClassifier(torch.nn.Module):
    def __init__(self, config, num_classes, predict_overrides=False):
        super().__init__()
        self.head = torch.nn.Linear(config.input_channels, num_classes)
        self.override_head = torch.nn.Linear(config.input_channels, 2) if predict_overrides else None
        self.received = None

    def forward(self, values, reconstruct=True):
        assert reconstruct is False
        assert self.training is False
        assert not torch.is_grad_enabled()
        self.received = values.detach().clone()
        features = values[:, :fourclass_data.VALID_FRAMES].mean(dim=1)
        output = {'logits': self.head(features)}
        if self.override_head is not None:
            output['override_percent'] = 150. * torch.sigmoid(self.override_head(features))
        return output


def save_checkpoint(path, family='CNN1D-VAE', names=None, *, synthetic=True):
    names = DEFAULT_NAMES if names is None else names
    config = TinyConfig(fourclass_data.model_input_length(family))
    model = TinyClassifier(config, len(names))
    with torch.no_grad():
        model.head.weight.zero_()
        model.head.bias.copy_(torch.arange(len(names), dtype=torch.float32))
    payload = {
        'task': 'classification', 'model_family': family, 'model_config': asdict(config),
        'sample_rate': 44100, 'valid_frames': 220500, 'class_names': names,
        'num_classes': len(names), 'normalizer': {'mean_pcm': [10., -20.], 'scale_pcm': [2., 4.]},
        'model_state_dict': model.state_dict(), 'training_state': {},
    }
    if synthetic:
        payload.update(synthetic_only=True, label_semantics='Artificial sine-amplitude tiers, not real fault truth.')
    torch.save(payload, path)
    return payload


def save_wav(path, frames=220500, sample_rate=44100, channels=2):
    pcm = np.empty((frames, channels), dtype='<i2')
    pcm[:, 0] = 12
    if channels == 2:
        pcm[:, 1] = -12
    with wave.open(str(path), 'wb') as wav:
        wav.setframerate(sample_rate); wav.setnchannels(channels); wav.setsampwidth(2)
        wav.writeframes(pcm.tobytes())


@pytest.mark.parametrize('family,length,padding', [('CNN1D-VAE', 220544, 44), ('LSTM-VAE', 220500, 0)])
def test_full_wav_reuses_saved_normalizer_and_shared_padding(tmp_path, monkeypatch, family, length, padding):
    checkpoint, wav = tmp_path/'saved.pt', tmp_path/'named_Non-conforming.wav'
    save_checkpoint(checkpoint, family)
    save_wav(wav)

    def forbidden(*args, **kwargs):
        raise AssertionError('Prediction must not fit statistics or reload current class labels')

    monkeypatch.setattr(fourclass_data, 'fit_normalizer', forbidden)
    monkeypatch.setattr(fourclass_data, 'load_class_names', forbidden, raising=False)
    engine = prediction.WavClassifier(checkpoint, family, TinyClassifier, TinyConfig, device='cpu')
    result = engine.predict_wav(wav)
    assert tuple(engine.model.received.shape) == (1, length, 2)
    np.testing.assert_array_equal(engine.model.received[0, :220500, 0].numpy(), np.ones(220500))
    np.testing.assert_array_equal(engine.model.received[0, :220500, 1].numpy(), np.full(220500, 2.))
    if padding:
        assert torch.count_nonzero(engine.model.received[0, 220500:]) == 0
    assert result['padded_frames'] == padding and result['duration_seconds'] == 5.0
    assert result['class_names'] == DEFAULT_NAMES
    assert result['num_classes'] == engine.model.head.out_features == 5
    assert list(result['class_probabilities']) == DEFAULT_NAMES
    assert result['predicted_label'] == 'Excellent'  # waveform filename is not a feature
    assert result['predicted_class_index'] == 4
    assert result['confidence'] == max(result['class_probabilities'].values())
    assert sum(result['class_probabilities'].values()) == pytest.approx(1., abs=1e-7)
    assert result['confidence_uncalibrated'] is True and result['normalizer_refitted'] is False
    assert result['synthetic_only'] is True


def test_checkpoint_class_count_and_order_are_preserved_for_other_labels(tmp_path):
    checkpoint, wav = tmp_path/'three_classes.pt', tmp_path/'signal.wav'
    names = ['state_c', 'state_a', 'state_b']
    save_checkpoint(checkpoint, names=names, synthetic=False)
    save_wav(wav)
    engine = prediction.WavClassifier(checkpoint, 'CNN1D-VAE', TinyClassifier, TinyConfig)
    result = engine.predict_wav(wav)
    assert engine.model.head.out_features == 3
    assert result['class_names'] == names
    assert list(result['class_probabilities']) == names
    assert result['num_classes'] == 3 and result['predicted_label'] == 'state_b'
    assert 'synthetic_only' not in result and 'label_semantics' not in result


def test_pcm_and_wav_share_preprocessing_and_predictions(tmp_path):
    checkpoint, wav = tmp_path/'saved.pt', tmp_path/'sample.wav'
    save_checkpoint(checkpoint)
    save_wav(wav)
    engine = prediction.WavClassifier(checkpoint, 'CNN1D-VAE', TinyClassifier, TinyConfig)
    sample_rate, pcm = fourclass_data.read_wav(wav)
    from_file = engine.predict_wav(wav)
    from_pcm = engine.predict_pcm(pcm, sample_rate)
    assert from_file == {**from_pcm, 'wav_file': str(wav.resolve())}
    assert engine.sample_rate == 44100 and engine.valid_frames == 220500
    with pytest.raises(ValueError, match='sample rate'):
        engine.predict_pcm(pcm, sample_rate=48000)


def test_multitask_checkpoint_returns_quality_and_override_outputs(tmp_path):
    path, wav = tmp_path / 'multitask.pt', tmp_path / 'sample.wav'
    payload = save_checkpoint(path)
    config = TinyConfig(fourclass_data.model_input_length('CNN1D-VAE'))
    model = TinyClassifier(config, len(DEFAULT_NAMES), predict_overrides=True)
    with torch.no_grad():
        model.head.weight.zero_()
        model.head.bias.copy_(torch.arange(len(DEFAULT_NAMES), dtype=torch.float32))
        model.override_head.weight.zero_()
        model.override_head.bias.zero_()
    payload.update(
        class_names=['1', '2', '3', '4', '5'],
        predict_overrides=True,
        model_state_dict=model.state_dict(),
    )
    torch.save(payload, path)
    save_wav(wav)

    engine = prediction.WavClassifier(path, 'CNN1D-VAE', TinyClassifier, TinyConfig, device='cpu')
    result = engine.predict_wav(wav)

    assert result['quality_classification'] == 5
    assert result['spindle_override_percent'] == pytest.approx(75.)
    assert result['feed_override_percent'] == pytest.approx(75.)


@pytest.mark.parametrize('change,match', [
    ({'task': 'reconstruction'}, 'classification checkpoint'),
    ({'model_family': 'LSTM-VAE'}, 'model_family'),
    ({'valid_frames': 2048}, '220500'),
    ({'sample_rate': 48000}, '44100'),
    ({'class_names': ['same', 'same']}, 'class_names'),
    ({'class_names': ['good', '']}, 'class_names'),
    ({'num_classes': 3}, 'num_classes'),
    ({'model_config': {'sequence_length': 2048, 'input_channels': 2, 'latent_dim': 16}}, 'input shape'),
    ({'normalizer': {'mean_pcm': [0., 0.], 'scale_pcm': [0., 1.]}}, 'positive scales'),
])
def test_incompatible_checkpoints_are_rejected(tmp_path, change, match):
    path = tmp_path/'checkpoint.pt'
    payload = save_checkpoint(path)
    payload.update(change)
    torch.save(payload, path)
    with pytest.raises(ValueError, match=match):
        prediction.WavClassifier(path, 'CNN1D-VAE', TinyClassifier, TinyConfig)


def test_legacy_fourclass_task_keeps_saved_mapping(tmp_path):
    path = tmp_path/'legacy_fourclass.pt'
    legacy_names = ['good', 'sufficient', 'bad', 'very_bad']
    payload = save_checkpoint(path, names=legacy_names)
    payload['task'] = 'fourclass'
    del payload['num_classes']
    torch.save(payload, path)
    engine = prediction.WavClassifier(path, 'CNN1D-VAE', TinyClassifier, TinyConfig)
    assert engine.class_names == legacy_names and engine.model.head.out_features == 4


@pytest.mark.parametrize('frames,rate,channels', [(220499, 44100, 2), (441000, 44100, 2), (220500, 48000, 2), (220500, 44100, 1)])
def test_wrong_length_or_wav_format_is_not_cropped_or_resampled(tmp_path, frames, rate, channels):
    checkpoint, wav = tmp_path/'saved.pt', tmp_path/'invalid.wav'
    save_checkpoint(checkpoint)
    save_wav(wav, frames, rate, channels)
    engine = prediction.WavClassifier(checkpoint, 'CNN1D-VAE', TinyClassifier, TinyConfig)
    with pytest.raises(ValueError):
        engine.predict_wav(wav)
    assert engine.model.received is None


def test_cli_writes_dynamic_probabilities_and_concise_english_output(tmp_path, capsys):
    checkpoint, wav, output = tmp_path/'saved weights.pt', tmp_path/'input sound.wav', tmp_path/'results'/'prediction.json'
    save_checkpoint(checkpoint)
    save_wav(wav)
    assert prediction.run_prediction(TinyClassifier, TinyConfig, 'CNN1D-VAE', [
        '--checkpoint', str(checkpoint), '--wav', str(wav), '--output', str(output), '--threads', '1',
    ]) == 0
    result = json.loads(output.read_text())
    assert result['checkpoint_file'] == str(checkpoint.resolve())
    assert result['predicted_label'] == 'Excellent'
    text = capsys.readouterr().out
    assert text.startswith('Checkpoint loaded successfully.\n' + '-'*64)
    assert text.rstrip().endswith('-'*64)
    assert list(result['class_probabilities']) == DEFAULT_NAMES
    assert all(f'{name}:' not in text for name in DEFAULT_NAMES)
    assert 'Time window: 0.000–5.000 s' in text
    assert 'Predicted quality: Excellent' in text
    assert 'uncalibrated' not in text
    assert 'Synthetic signal classes; scores are not real fault or machining-quality probabilities.' not in text


def test_cli_does_not_overwrite_source_checkpoint(tmp_path):
    checkpoint, wav = tmp_path/'saved.pt', tmp_path/'input.wav'
    save_checkpoint(checkpoint); save_wav(wav)
    original = checkpoint.read_bytes()
    with pytest.raises(SystemExit) as raised:
        prediction.run_prediction(TinyClassifier, TinyConfig, 'CNN1D-VAE', [
            '--checkpoint', str(checkpoint), '--wav', str(wav), '--output', str(checkpoint),
        ])
    assert raised.value.code == 2 and checkpoint.read_bytes() == original
