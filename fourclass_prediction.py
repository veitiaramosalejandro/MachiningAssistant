"""Single complete five-second WAV classification using a saved class mapping.

The module name is retained for the initial four-class workflow. Class names and
head size come from the checkpoint, never from the current dataset labels.json.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch

from Dataset.Preprocessing import fourclass_data
from Dataset.Preprocessing.quality_context import (
    MAX_ADJUSTMENT_PERCENT, MIN_ADJUSTMENT_PERCENT, context_for_recording, context_size,
    context_values, encode_context, model_context_features, normalize_category, read_context_timeline,
)
from device_support import resolve_device


MATERIAL_DISPLAY_NAMES = {
    'aço inox': 'Stainless steel',
    'aco inox': 'Stainless steel',
    'stainless steel': 'Stainless steel',
    'aço 2316': '2316 steel',
    'aco 2316': '2316 steel',
    '2316 steel': '2316 steel',
    'aço': 'Steel',
    'aco': 'Steel',
    'steel': 'Steel',
}
OPERATION_DISPLAY_NAMES = {
    'acabamento': 'Finishing',
    'acertar planos na caixa': 'Leveling flat surfaces in the pocket',
    'apenas rotação': 'Spindle rotation only',
    'aquecimento': 'Warm-up',
    'desbaste': 'Roughing',
    'desbaste de superfície 1, com passos laterais': 'Surface 1 roughing with lateral passes',
    'desbaste de superfície 2, com passos laterais': 'Surface 2 roughing with lateral passes',
    'desbaste dos locks em vortex - abertura de caixa': 'Pocket roughing',
    'limpeza ar': 'Air cleaning',
    'limpeza ar + rotação': 'Air cleaning with spindle rotation',
    'limpeza ar + rotação + movimento': 'Air cleaning with spindle rotation and axis movement',
    'limpeza água': 'Water cleaning',
    'limpeza água (interna)': 'Internal water cleaning',
    'limpeza água + rotação': 'Water cleaning with spindle rotation',
    'limpeza água + rotação + movimento': 'Water cleaning with spindle rotation and axis movement',
    'máquina parada': 'Machine stopped',
    'medição': 'Measurement',
    'medição da ferramenta': 'Tool measurement',
    'troca de ferramenta': 'Tool change',
}
STRATEGY_DISPLAY_NAMES = {'vortex': 'Vortex', 'raster flat': 'Raster flat', 'offset flat': 'Offset flat'}
TOOL_DISPLAY_NAMES = {
    'apalpador': 'Touch probe',
    'fresa de desbaste': 'Roughing mill',
    'fresa de topo': 'End mill',
    'freza de topo': 'End mill',
    'roca de desbaste': 'Roughing cutter',
    'roca de acabamento': 'Finishing cutter',
}


def display_name(value, names):
    key = normalize_category(value)
    if key is None:
        return None
    return names.get(key, value.strip())


def print_adjustment_recommendations(result):
    for name in ('feed', 'spindle'):
        percent_range = result.get(f'recommended_{name}_percent_range')
        band = result.get(f'recommended_{name}_band')
        if percent_range is not None:
            lower, upper = percent_range
            recommendation = f'{lower:g}% to {upper:g}%'
        elif band is not None:
            recommendation = f'Band {band}'
        else:
            recommendation = 'Unavailable'
        print(f'Recommended {name} adjustment: {recommendation}', flush=True)


def print_quality_result(result, start_s, end_s):
    print(' Input Context '.center(64, '-'), flush=True)
    print(f"Time window: {start_s:.3f}–{end_s:.3f} s", flush=True)
    if 'part_material_display' in result:
        print(f"Material: {result['part_material_display']}", flush=True)
    if 'machining_context' in result:
        context = result['machining_context']
        print(f"Operation: {context['operation'] or 'Unavailable'}", flush=True)
        print(f"Strategy: {context['strategy'] or 'Unavailable'}", flush=True)
        tool = [context['tool_type']] if context['tool_type'] else []
        if context['tool_diameter_mm'] is not None:
            tool.append(f"{context['tool_diameter_mm']:g} mm diameter")
        if context['tool_flutes'] is not None:
            flutes = int(context['tool_flutes'])
            tool.append(f"{flutes} {'flute' if flutes == 1 else 'flutes'}")
        print(f"Tool: {' | '.join(tool) or 'Unavailable'}", flush=True)
        for name in ('feed', 'spindle'):
            percent = context[f'{name}_adjustment_percent']
            status = context.get(f'{name}_adjustment_status')
            if percent is not None:
                display = f'{percent:.2f}'.rstrip('0').rstrip('.') + '%'
                if status == 'outside_range':
                    display += f' (outside model range {MIN_ADJUSTMENT_PERCENT}–{MAX_ADJUSTMENT_PERCENT}%)'
            elif status == 'changed_within_window':
                display = 'Changed during this window'
            elif status == 'partially_recorded':
                display = 'Partially recorded'
            else:
                display = 'Unavailable'
            print(f'Current {name} adjustment: {display}', flush=True)
    print(' Prediction Results '.center(64, '-'), flush=True)
    print(f"Predicted quality: {result['predicted_label']}", flush=True)
    if 'recommended_feed_band' in result or 'recommended_spindle_band' in result:
        print_adjustment_recommendations(result)


def wav_context_timeline(predictor, wav_path, context_path=None):
    """Read context whose zero time matches the input WAV playback clock."""
    if context_path is not None:
        return read_context_timeline(context_path)
    requires_context = bool(getattr(predictor, 'context_schema', None))
    wav_path = Path(wav_path).expanduser().resolve()
    if wav_path.name == 'audio_000000.wav' and (requires_context or isinstance(predictor, WavClassifier)):
        try:
            timeline = context_for_recording(wav_path.parent)
        except (OSError, ValueError):
            if requires_context:
                raise
        else:
            if timeline.source_path is not None:
                return timeline
    if requires_context:
        raise ValueError('This checkpoint requires CNC context. Provide --context with a JSON file aligned to the WAV.')
    return None


def load_material_quality_heads(model, states):
    """Restore any explicitly saved specialist heads on the same encoder."""
    if not isinstance(states, dict):
        raise ValueError('material_quality_heads must map material names to saved head weights')
    heads = {}
    for material, weights in states.items():
        key = normalize_category(material)
        if key is None or key in heads:
            raise ValueError(f'Invalid or duplicate expert material: {material!r}')
        head = deepcopy(model.quality_head)
        head.load_state_dict(weights)
        heads[key] = head.eval()
    return heads


class WavClassifier:
    def __init__(self, checkpoint, model_family, classifier_type, config_type, device='auto'):
        self.checkpoint_file = Path(checkpoint).expanduser().resolve()
        state = torch.load(self.checkpoint_file, weights_only=True, map_location='cpu')
        if state.get('task') not in ('classification', 'fourclass'):
            raise ValueError('Expected a WAV classification checkpoint; reconstruction and MSM checkpoints are unsupported')
        if state.get('model_family') != model_family:
            raise ValueError(f'Checkpoint model_family must be {model_family}')
        if state.get('sample_rate') != fourclass_data.SAMPLE_RATE or state.get('valid_frames') != fourclass_data.VALID_FRAMES:
            raise ValueError('Checkpoint must describe a complete 44100 Hz, 220500-frame WAV sample')
        names = state.get('class_names')
        if (not isinstance(names, (list, tuple)) or len(names) < 2
                or any(not isinstance(name, str) or not name.strip() for name in names)
                or len(set(names)) != len(names)):
            raise ValueError('Checkpoint class_names must contain at least two distinct nonempty names')
        if state.get('num_classes', len(names)) != len(names):
            raise ValueError('Checkpoint num_classes differs from class_names')
        self.class_names = list(names)
        self.sample_rate = state['sample_rate']
        self.valid_frames = state['valid_frames']
        self.input_length = fourclass_data.model_input_length(model_family)
        config = state.get('model_config')
        if (not isinstance(config, dict) or config.get('sequence_length') != self.input_length
                or config.get('input_channels') != fourclass_data.CHANNELS):
            raise ValueError(f'Checkpoint input shape must be ({self.input_length}, 2) for {model_family}')
        normalizer = state.get('normalizer', {})
        try:
            mean = np.asarray(normalizer['mean_pcm'], dtype=np.float64)
            scale = np.asarray(normalizer['scale_pcm'], dtype=np.float64)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError('Checkpoint lacks a valid saved PCM normalizer') from exc
        if (mean.shape != (2,) or scale.shape != (2,) or not np.isfinite(mean).all()
                or not np.isfinite(scale).all() or np.any(scale <= 0)):
            raise ValueError('Checkpoint normalizer needs two finite means and positive scales')
        self.normalizer = {'mean_pcm': mean.tolist(), 'scale_pcm': scale.tolist()}
        if 'model_state_dict' not in state:
            raise ValueError('Checkpoint lacks model_state_dict')
        self.device = resolve_device(device)
        self.context_schema = state.get('context_schema') or None
        self.predict_overrides = bool(state.get('predict_overrides', False))
        constructor_options = {'context_dim': context_size(self.context_schema)} if self.context_schema else {}
        if self.predict_overrides:
            constructor_options['predict_overrides'] = True
        self.model = classifier_type(config_type(**config), num_classes=len(self.class_names), **constructor_options)
        self.model.load_state_dict(state['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        self.material_quality_heads = load_material_quality_heads(self.model, state.get('material_quality_heads', {}))
        self.model_family = model_family
        self.framing_metadata = {}
        if model_family == 'LSTM-VAE':
            frame_size = config.get('frame_size', 1)
            recurrent_steps = (self.input_length+frame_size-1)//frame_size
            self.framing_metadata = {'lstm_frame_size': frame_size, 'recurrent_steps': recurrent_steps,
                                     'lstm_frame_padding_frames': recurrent_steps*frame_size-self.input_length}
        self.label_metadata = {
            key: state[key] for key in (
                'label_semantics', 'synthetic_only', 'quality_target',
                'dataset_version', 'targets_trained', 'context_contract',
                'context_used', 'override_outputs_available',
                'scores_calibrated', 'validated_for_real_machine_faults',
                'validated_with_real_data', 'quality_class_map',
            ) if key in state
        }

    def predict_wav(self, path, context=None):
        wav_file = Path(path).expanduser().resolve()
        sample_rate, pcm = fourclass_data.read_wav(wav_file, expected_frames=self.valid_frames)
        if context is None:
            timeline = wav_context_timeline(self, wav_file)
            if timeline is not None:
                context = timeline.for_prediction_window(0., self.valid_frames / self.sample_rate)
        return {**self.predict_pcm(pcm, sample_rate=sample_rate, context=context), 'wav_file': str(wav_file)}

    def predict_pcm(self, pcm, sample_rate=44100, context=None):
        """Classify one complete window of raw PCM counts from a file or stream."""
        if sample_rate != self.sample_rate:
            raise ValueError(f'Expected sample rate {self.sample_rate}, received {sample_rate}')
        if context is not None and not isinstance(context, dict):
            raise ValueError('CNC context must be an object')
        if self.context_schema and context is None:
            raise ValueError('This checkpoint requires a CNC context object for the PCM window.')
        context_input = context_values(context)
        material = context_input['part_material']
        material_key = normalize_category(material)
        material_display = 'Unknown' if material_key is None else MATERIAL_DISPLAY_NAMES.get(material_key, 'Unmapped material')
        expert = self.material_quality_heads.get(material_key)
        model_options = {'quality_head': expert} if expert is not None else {}
        prepared = fourclass_data.prepare_signal(
            pcm, self.normalizer, self.input_length, valid_frames=self.valid_frames,
        )
        tensor = torch.from_numpy(np.ascontiguousarray(prepared))[None].to(self.device)
        with torch.inference_mode():
            if self.context_schema:
                features = torch.from_numpy(
                    encode_context(model_context_features(context), self.context_schema)
                )[None].to(self.device)
                model_options['context'] = features
            output = self.model(tensor, reconstruct=False, **model_options)
            logits = output['logits']
            if tuple(logits.shape) != (1, len(self.class_names)) or not torch.isfinite(logits).all():
                raise RuntimeError('Classifier returned invalid class logits')
            probabilities = logits.softmax(dim=-1)[0].cpu().tolist()
            override_percent = None
            if self.predict_overrides:
                override_tensor = output.get('override_percent')
                if override_tensor is None or tuple(override_tensor.shape) != (1, 2):
                    raise RuntimeError('Multitask checkpoint returned no spindle/feed override outputs')
                override_percent = override_tensor[0].cpu().tolist()
        predicted = int(np.argmax(probabilities))
        predicted_quality = self.class_names[predicted]
        try:
            quality_classification = int(float(predicted_quality))
        except (TypeError, ValueError):
            quality_classification = predicted_quality
        return {
            'task': 'classification', 'model_family': self.model_family,
            'device': str(self.device),
            'checkpoint_file': str(self.checkpoint_file),
            'sample_rate': sample_rate, 'valid_frames': self.valid_frames,
            'duration_seconds': self.valid_frames/sample_rate,
            'model_input_length': self.input_length,
            'padded_frames': self.input_length-self.valid_frames,
            'num_classes': len(self.class_names), 'class_names': self.class_names,
            'predicted_class_index': predicted, 'predicted_label': self.class_names[predicted],
            'quality_classification': quality_classification,
            'spindle_override_percent': override_percent[0] if override_percent is not None else None,
            'feed_override_percent': override_percent[1] if override_percent is not None else None,
            'quality_label': self.class_names[predicted],
            'part_material': material.strip() if material_key is not None else None,
            'part_material_display': material_display,
            'machining_context': {
                'operation': display_name(context_input['operation'], OPERATION_DISPLAY_NAMES),
                'strategy': display_name(context_input['strategy'], STRATEGY_DISPLAY_NAMES),
                'tool_type': display_name(context_input['tool_type'], TOOL_DISPLAY_NAMES),
                'tool_diameter_mm': context_input['tool_diameter_mm'],
                'tool_flutes': context_input['tool_flutes'],
                'feed_adjustment_percent': context_input['feed_adjustment_percent'],
                'spindle_adjustment_percent': context_input['spindle_adjustment_percent'],
                'feed_adjustment_status': context_input['feed_adjustment_status'],
                'spindle_adjustment_status': context_input['spindle_adjustment_status'],
            },
            'quality_expert': f'material:{material_key}' if expert is not None else 'general',
            'recommended_feed_band': None, 'recommended_spindle_band': None,
            'recommended_feed_percent_range': None, 'recommended_spindle_percent_range': None,
            'context_used': self.context_schema is not None,
            'context_snapshot_available': bool(context),
            'confidence': probabilities[predicted], 'confidence_uncalibrated': True,
            'class_probabilities': dict(zip(self.class_names, probabilities)),
            'normalizer_refitted': False, **self.framing_metadata, **self.label_metadata,
        }


# Compatibility for callers using the name proposed for the initial four classes.
FourClassPredictor = WavClassifier


def run_prediction(StateClassifier, ModelConfig, model_family, argv=None):
    parser = argparse.ArgumentParser(description='Classify one complete five-second stereo PCM16 WAV using saved weights.')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--wav', type=Path, required=True)
    parser.add_argument('--context', type=Path, help='Context JSON on the same playback clock as the WAV')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto',
                        help='auto: use CUDA after a successful probe, otherwise CPU (default)')
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error('--threads must be positive')
    output = args.output.expanduser().resolve()
    if output in (args.checkpoint.expanduser().resolve(), args.wav.expanduser().resolve()):
        parser.error('Output JSON must not overwrite the checkpoint or WAV')
    torch.set_num_threads(args.threads)
    predictor = WavClassifier(args.checkpoint, model_family, StateClassifier, ModelConfig, device=args.device)
    try:
        timeline = wav_context_timeline(predictor, args.wav, args.context)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if timeline is not None and output in timeline.source_files:
        parser.error('Output JSON must not overwrite the input context')
    context = timeline.for_prediction_window(0., predictor.valid_frames / predictor.sample_rate) if timeline else None
    print('Checkpoint loaded successfully.', flush=True)
    result = predictor.predict_wav(args.wav, context=context)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print('-' * 64, flush=True)
    print(f'Device: {predictor.device}', flush=True)
    print_quality_result(result, 0., result['duration_seconds'])
    print('-' * 64, flush=True)
    return 0
