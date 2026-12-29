"""Supervised classification of complete raw WAV samples with VAE encoders.

Class names come from labels.json, and each run rereads train/val/test CSVs.
The module name is retained for the original four-class dataset; class count
and label names are configurable. The public CLI always uses full five-second
signals; valid_frames is injectable only through the Python test interface.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from Dataset.Preprocessing.fourclass_data import (
    DEFAULT_DATA_DIR, SAMPLE_RATE, VALID_FRAMES, RawFourClassDataset,
    fit_normalizer, load_class_names, load_manifest, load_recorded_quality, model_input_length,
)
from Dataset.Preprocessing.active_dataset import resolve_dataset_dir
from Dataset.Preprocessing.quality_context import (
    context_for_recording, context_size, encode_context, fit_context_schema,
    model_context_features, override_target_values,
)
from device_support import resolve_device
from training_support import (
    atomic_json, atomic_torch_save, capture_rng_state, clone_model_state,
    prepare_run_directory, restore_rng_state,
)


SPLITS = ('train', 'val', 'test')
DEFAULT_CONTEXT_DATA_DIR = Path(__file__).resolve().parent / 'Dataset' / 'Data'
DEFAULTS = {'epochs': 20, 'batch_size': 1, 'learning_rate': .0001,
            'reconstruction_weight': .05, 'beta': .001, 'gradient_clip': 5.,
            'threads': 2, 'seed': 42, 'eval_every': 20, 'test_during_training': True,
            'device': 'auto', 'with_context': False, 'quality_target': 'csv',
            'context_data_dir': str(DEFAULT_CONTEXT_DATA_DIR), 'predict_overrides': False}
LOCKED_SETTINGS = ('data_dir', 'batch_size', 'learning_rate', 'reconstruction_weight',
                   'beta', 'gradient_clip', 'seed', 'threads', 'with_context',
                   'quality_target', 'context_data_dir', 'predict_overrides')


def joint_loss(output, labels, signal, valid_frames, reconstruction_weight=.05, beta=.001,
               override_targets=None, override_loss_weight=1.0, class_weights=None):
    """Only valid PCM frames contribute to reconstruction MSE; CNN padding does not."""
    ce = F.cross_entropy(output['logits'], labels, weight=class_weights)
    mse = ce.new_zeros(())
    if 'reconstruction' in output:
        if output['reconstruction'].shape != signal.shape:
            raise ValueError('Reconstruction and input tensor shapes differ')
        mse = F.mse_loss(output['reconstruction'][:, :valid_frames], signal[:, :valid_frames])
    elif reconstruction_weight > 0:
        raise ValueError('Positive reconstruction_weight requires a reconstruction output')
    mu, logvar = output['mu'], output['logvar']
    kl = (-.5*(1 + logvar - mu.square() - logvar.exp()).sum(dim=-1)).mean()
    override_loss = ce.new_zeros(())
    if 'override_percent' in output:
        if override_targets is None:
            raise ValueError('override_targets are required by the multitask model')
        if tuple(override_targets.shape) != tuple(output['override_percent'].shape):
            raise ValueError('override_targets must have shape (batch, 2)')
        if not torch.isfinite(override_targets).all() or not ((override_targets >= 0) & (override_targets <= 150)).all():
            raise ValueError('override_targets must contain finite percentages in the 0..150 range')
        override_loss = F.mse_loss(output['override_percent'] / 150., override_targets / 150.)
    elif override_targets is not None:
        raise ValueError('override_targets were supplied to a quality-only model')
    return {'loss': ce + reconstruction_weight*mse + beta*kl + override_loss_weight*override_loss,
            'ce_loss': ce, 'reconstruction_loss': mse, 'kl_loss': kl,
            'override_loss': override_loss}


def clip_gradients(parameters, max_norm):
    """Clip finite gradients even when their float32 norm reduction overflows.

    The normal path retains PyTorch's clipping behavior. The fallback computes
    only the reduction in float64; actual NaN/Inf gradients still stop the run.
    """
    parameters = list(parameters)
    try:
        return torch.nn.utils.clip_grad_norm_(parameters, max_norm, error_if_nonfinite=True)
    except RuntimeError:
        gradients = [parameter.grad.detach() for parameter in parameters if parameter.grad is not None]
        if not gradients or any(not torch.isfinite(gradient).all() for gradient in gradients):
            raise
        norms = torch.stack([torch.linalg.vector_norm(gradient, dtype=torch.float64) for gradient in gradients])
        total_norm = torch.linalg.vector_norm(norms)
        if not torch.isfinite(total_norm):
            raise
        coefficient = min(1., float(max_norm / (total_norm + 1e-6)))
        with torch.no_grad():
            for gradient in gradients:
                gradient.mul_(coefficient)
        return total_norm


def classification_metrics(truth, predicted, class_names):
    classes = len(class_names)
    matrix = np.zeros((classes, classes), dtype=np.int64)
    truth = np.asarray(truth, dtype=np.int64)
    predicted = np.asarray(predicted, dtype=np.int64)
    np.add.at(matrix, (truth, predicted), 1)
    diagonal = matrix.diagonal().astype(np.float64)
    support = matrix.sum(axis=1)
    precision = np.divide(diagonal, matrix.sum(axis=0), out=np.zeros(classes), where=matrix.sum(axis=0) != 0)
    recall = np.divide(diagonal, support, out=np.zeros(classes), where=support != 0)
    f1 = np.divide(2*precision*recall, precision+recall, out=np.zeros(classes), where=precision+recall != 0)
    return {'accuracy': float(diagonal.sum()/len(truth)),
            'macro_precision': float(precision.mean()), 'macro_recall': float(recall.mean()),
            'macro_f1': float(f1.mean()),
            'balanced_accuracy': float(recall[support > 0].mean()), 'sample_count': int(len(truth)),
            'confusion_matrix': matrix.tolist(),
            'per_class': [{'class_id': index, 'class_name': name, 'precision': float(precision[index]),
                           'recall': float(recall[index]), 'f1': float(f1[index]), 'support': int(support[index])}
                          for index, name in enumerate(class_names)]}


def confidence_calibration_metrics(truth, probabilities, bins=10):
    """Measure confidence calibration without claiming that it is calibrated."""
    truth = np.asarray(truth, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if len(truth) == 0:
        return {'sample_count': 0, 'expected_calibration_error': None, 'bins': []}
    predicted = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    correctness = (predicted == truth).astype(np.float64)
    entries = []
    ece = 0.0
    for lower, upper in zip(np.linspace(0., 1., bins, endpoint=False), np.linspace(0., 1., bins + 1)[1:]):
        selected = (confidence >= lower) & (confidence <= upper if upper == 1. else confidence < upper)
        if not selected.any():
            continue
        count = int(selected.sum())
        mean_confidence = float(confidence[selected].mean())
        accuracy = float(correctness[selected].mean())
        ece += count / len(truth) * abs(mean_confidence - accuracy)
        entries.append({'lower': float(lower), 'upper': float(upper), 'count': count,
                        'confidence': mean_confidence, 'accuracy': accuracy})
    return {'sample_count': int(len(truth)), 'expected_calibration_error': float(ece), 'bins': entries}


def complete_metrics(metrics):
    """Add P/R to older reports from their saved confusion matrix, in place."""
    if metrics is None:
        return None
    if 'macro_precision' not in metrics or 'macro_recall' not in metrics:
        matrix = np.asarray(metrics['confusion_matrix'], dtype=np.float64)
        diagonal = matrix.diagonal()
        predicted_counts, true_counts = matrix.sum(axis=0), matrix.sum(axis=1)
        precision = np.divide(diagonal, predicted_counts, out=np.zeros(len(matrix)), where=predicted_counts != 0)
        recall = np.divide(diagonal, true_counts, out=np.zeros(len(matrix)), where=true_counts != 0)
        metrics.setdefault('macro_precision', float(precision.mean()))
        metrics.setdefault('macro_recall', float(recall.mean()))
    return metrics


def restore_history_metrics(history, evaluations):
    """Keep old checkpoint histories usable when the CSV gains P/R columns."""
    by_epoch = {}
    for entry in evaluations:
        by_epoch[entry['epoch']] = {
            'val': complete_metrics(entry.get('validation')),
            'test': complete_metrics(entry.get('test')),
        }
    for row in history:
        for split in ('val', 'test'):
            metrics = by_epoch.get(row['epoch'], {}).get(split)
            for name in ('macro_precision', 'macro_recall'):
                row[f'{split}_{name}'] = metrics[name] if metrics is not None else row.get(f'{split}_{name}')


def format_classification_metrics(metrics):
    """Use the same named aggregate metrics in training and independent tests."""
    message = (f'ACC={metrics["accuracy"]:.6f}; P(macro)={metrics["macro_precision"]:.6f}; '
               f'R(macro)={metrics["macro_recall"]:.6f}; F1(macro)={metrics["macro_f1"]:.6f}')
    loss_names = ('loss', 'ce_loss', 'reconstruction_loss', 'kl_loss', 'override_loss')
    if all(name in metrics for name in loss_names[:4]):
        message += (f'; Loss={metrics["loss"]:.6f}; CE={metrics["ce_loss"]:.6f}; '
                    f'MSE={metrics["reconstruction_loss"]:.6f}; KL={metrics["kl_loss"]:.6f}')
        if 'override_loss' in metrics:
            message += f'; Override={metrics["override_loss"]:.6f}'
    return message


def section_heading(title):
    return f' {title} '.center(64, '-')


def evaluate(model, loader, class_names, valid_frames=VALID_FRAMES,
             reconstruction_weight=.05, beta=.001, class_weights=None):
    model.eval()
    device = next(model.parameters()).device
    truths, scores, override_truths, override_predictions = [], [], [], []
    loss_sums = {'loss': 0., 'ce_loss': 0., 'reconstruction_loss': 0.,
                 'kl_loss': 0., 'override_loss': 0.}
    sample_count = 0
    predict_overrides = bool(getattr(model, 'predict_overrides', False))
    with torch.inference_mode():
        for signal, labels, *extras in loader:
            # Classification uses mu; eval mode also disables latent sampling.
            inputs = {}
            if getattr(model, 'context_dim', 0):
                if not extras:
                    raise ValueError('Context is required by this model')
                inputs['context'] = extras.pop(0).to(device)
            targets = extras.pop(0).to(device) if predict_overrides and extras else None
            signal = signal.to(device)
            labels = labels.to(device)
            output = model(signal, reconstruct=reconstruction_weight > 0, **inputs)
            logits = output['logits']
            probabilities = logits.softmax(dim=-1)
            if not torch.isfinite(probabilities).all():
                raise RuntimeError('Non-finite class scores')
            values = joint_loss(
                output, labels, signal, valid_frames, reconstruction_weight, beta,
                override_targets=targets, class_weights=class_weights,
            )
            batch_size = len(labels)
            sample_count += batch_size
            for key in loss_sums:
                loss_sums[key] += float(values[key].detach()) * batch_size
            truths.append(labels.cpu().numpy()); scores.append(probabilities.cpu().numpy())
            if predict_overrides:
                if targets is None or 'override_percent' not in output:
                    raise ValueError('Multitask evaluation requires override targets and model outputs')
                override_truths.append(targets.cpu().numpy())
                override_predictions.append(output['override_percent'].cpu().numpy())
    truth, probabilities = np.concatenate(truths), np.concatenate(scores)
    metrics = classification_metrics(truth, probabilities.argmax(axis=1), class_names)
    metrics.update({key: value / sample_count for key, value in loss_sums.items()})
    if predict_overrides:
        actual = np.concatenate(override_truths)
        predicted = np.concatenate(override_predictions)
        errors = predicted - actual
        metrics['override_mae'] = float(np.abs(errors).mean())
        metrics['override_mse'] = float(np.square(errors).mean())
        metrics['spindle_override_mae'] = float(np.abs(errors[:, 0]).mean())
        metrics['feed_override_mae'] = float(np.abs(errors[:, 1]).mean())
        return metrics, truth, probabilities, actual, predicted
    return metrics, truth, probabilities


def data_identity(data_dir, rows, class_names, valid_frames):
    """Record selected sample identities and WAV metadata, without signal hashing."""
    identity_rows = []
    for row in rows:
        stat = (data_dir/row['wav_file']).stat()
        identity_rows.append({**row, 'wav_bytes': stat.st_size, 'wav_mtime_ns': stat.st_mtime_ns})
    return {'data_dir': str(data_dir), 'class_names': list(class_names),
            'valid_frames': valid_frames, 'ordered_samples': identity_rows}


def _write_csv(path, rows):
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8-sig', newline='') as handle:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader(); writer.writerows(rows)
    temporary.replace(path)


def _save_history(output, history, evaluations):
    atomic_json(history, output/'history.json')
    atomic_json(evaluations, output/'evaluations.json')
    if history:
        _write_csv(output/'training_history.csv', history)


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, help='Dataset/WAV root; defaults to the --csv parent or the active dataset')
    parser.add_argument('--csv', type=Path, help='One combined samples.csv with a split column for train/val/test')
    parser.add_argument('--with-context', action=argparse.BooleanOptionalAction, default=None,
                        help='Use synchronized audio and CNC context in the quality classification head')
    parser.add_argument('--predict-overrides', action=argparse.BooleanOptionalAction, default=None,
                        help='Train spindle/feed override regression heads from recorded context targets')
    parser.add_argument('--context-data-dir', type=Path,
                        help='Root containing recording folders and their contexts.json or metadata.json (default Dataset/Data)')
    parser.add_argument('--quality-target', choices=('csv', 'recorded'),
                        help='csv: training label/label_index (default); recorded: use annotated quality scores from original segments.csv')
    parser.add_argument('--output-dir', type=Path, help='New empty run directory; default: runs/train/<timestamp>/classification/<model>')
    parser.add_argument('--resume', type=Path, help='Matching full classification checkpoint; reconstruction/MSM checkpoints are not accepted')
    parser.add_argument('--epochs', type=int, help='Total target epoch, including completed epochs; default 20')
    parser.add_argument('--batch-size', type=int, help='Default 1 for full five-second waveforms')
    parser.add_argument('--lstm-frame-size', type=int,
                        help='LSTM only: raw sample frames per recurrent step; fresh default 441 (10 ms); 1 keeps the legacy layout. Ignored by CNN.')
    parser.add_argument('--learning-rate', '--lr', dest='learning_rate', type=float,
                        help='Fresh-run default 0.0001; a full resume retains its saved learning rate')
    parser.add_argument('--reconstruction-weight', type=float)
    parser.add_argument('--beta', type=float)
    parser.add_argument('--gradient-clip', type=float)
    parser.add_argument('--threads', type=int)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'),
                        help='Default auto: use CUDA after a successful compute probe, otherwise CPU')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--eval-every', type=int, help='Evaluate validation and test every N epochs; default 20; also evaluate the final epoch')
    parser.add_argument('--test-during-training', action=argparse.BooleanOptionalAction, default=None,
                        help='Observe periodic test scores without using them to select best; default enabled')
    return parser


def _settings(args, previous):
    settings = {**DEFAULTS, 'data_dir': str(DEFAULT_DATA_DIR.resolve()), 'csv': None}
    if previous is not None:
        settings.update(previous['settings'])
    elif args.data_dir is None:
        settings['data_dir'] = str(args.csv.expanduser().resolve().parent if args.csv is not None else resolve_dataset_dir())
    for key in settings:
        requested = getattr(args, key)
        if requested is None:
            continue
        if key in ('data_dir', 'csv', 'context_data_dir'):
            requested = str(Path(requested).expanduser().resolve())
        if previous is not None and key == 'csv' and requested != settings['csv']:
            raise ValueError('Resume CSV differs from the saved input. Start a new run to select a different CSV.')
        if previous is not None and key in LOCKED_SETTINGS and requested != settings[key]:
            raise ValueError(f'Resume setting mismatch for {key}: saved {settings[key]!r}, requested {requested!r}')
        settings[key] = requested
    settings['data_dir'] = str(Path(settings['data_dir']).expanduser().resolve())
    if settings['csv'] is not None:
        settings['csv'] = str(Path(settings['csv']).expanduser().resolve())
    if settings['predict_overrides']:
        # Override targets come from the synchronized CNC context; training
        # without context would be an invalid model contract.
        settings['with_context'] = True
    for key in ('epochs', 'batch_size', 'threads', 'eval_every'):
        if settings[key] < 1:
            raise ValueError(f'{key} must be positive')
    for key in ('learning_rate', 'gradient_clip'):
        if not np.isfinite(settings[key]) or settings[key] <= 0:
            raise ValueError(f'{key} must be finite and positive')
    for key in ('reconstruction_weight', 'beta'):
        if not np.isfinite(settings[key]) or settings[key] < 0:
            raise ValueError(f'{key} must be finite and nonnegative')
    return settings


def run_training(StateClassifier, ModelConfig, model_family, argv=None, *, valid_frames=VALID_FRAMES):
    args = _parser().parse_args(argv)
    if args.lstm_frame_size is not None and args.lstm_frame_size < 1:
        raise ValueError('lstm_frame_size must be a positive integer')
    resume_path = args.resume.expanduser().resolve() if args.resume is not None else None
    checkpoint = None
    if resume_path is not None:
        if not resume_path.is_file():
            raise FileNotFoundError(f'Resume checkpoint not found: {resume_path}')
        checkpoint = torch.load(resume_path, map_location='cpu', weights_only=True)
        if checkpoint.get('task') != 'classification' or checkpoint.get('model_family') != model_family:
            raise ValueError('Resume requires a matching classification checkpoint, not reconstruction or MSM weights')
        if not isinstance(checkpoint.get('training_state'), dict):
            raise ValueError('Checkpoint has no complete classification training state; weights-only continuation is unsupported')
        if checkpoint.get('sample_rate') != SAMPLE_RATE or checkpoint.get('valid_frames') != valid_frames:
            raise ValueError('Resume sample rate or valid signal length differs')
    previous = checkpoint['training_state'] if checkpoint is not None else None
    settings = _settings(args, previous)
    if checkpoint is not None and bool(checkpoint.get('predict_overrides', False)) != bool(settings['predict_overrides']):
        raise ValueError('Resume predict_overrides setting differs from the checkpoint')
    data_dir = Path(settings['data_dir'])
    if settings['csv'] is not None and not Path(settings['csv']).is_file():
        raise FileNotFoundError(f'Combined CSV file not found: {settings["csv"]}')
    recorded_quality = settings['quality_target'] == 'recorded'
    if recorded_quality:
        class_names, rows = load_recorded_quality(data_dir, valid_frames=valid_frames, csv_path=settings['csv'])
    else:
        class_names = list(load_class_names(data_dir))
        rows = load_manifest(data_dir, valid_frames=valid_frames, csv_path=settings['csv'])
    context_schema = None
    override_excluded = []
    if settings['with_context']:
        context_root = Path(settings['context_data_dir'])
        if not context_root.is_dir():
            raise FileNotFoundError(f'Context recording root not found: {context_root}')
        timelines = {}
        eligible_rows = []
        for row in rows:
            recording = row['recording_id']
            if recording not in timelines:
                folder = context_root / recording
                if not folder.is_dir() or Path(recording).parts != (recording,):
                    raise ValueError(f'No matching recording folder for context: {folder}')
                timelines[recording] = context_for_recording(folder)
            # Always keep a complete observed context for audit, but expose a
            # target-free copy to the encoder.  In particular, AdjustmentPercent
            # and adjusted RPM/feed are forbidden model features even when the
            # override heads are disabled: otherwise the same target leaks into
            # the quality head.
            observed_context = timelines[recording].for_prediction_window(
                row['start_seconds'], row['end_seconds_exclusive']
            )
            row['observed_context'] = deepcopy(observed_context)
            row['context'] = model_context_features(observed_context)
            if settings['predict_overrides']:
                # Preserve raw percentages here.  ``for_window`` uses the
                # feature range (70..150), while the output contract is
                # 0..150.  The target is never derived from another field.
                values = override_target_values(observed_context)
                targets = (
                    values.get('spindle_override_percent'),
                    values.get('feed_override_percent'),
                )
                if any(value is None or not np.isfinite(value) or not 0 <= value <= 150 for value in targets):
                    override_excluded.append({
                        'sample_id': row['sample_id'],
                        'reason': 'missing_or_invalid_override_target',
                    })
                    continue
                row['override_targets'] = [float(targets[0]), float(targets[1])]
            eligible_rows.append(row)
        rows = eligible_rows
        train_contexts = [row['context'] for row in rows if row['split'] == 'train']
        if not any(train_contexts):
            raise ValueError('No usable CNC context found in the selected training windows')
        context_schema = (checkpoint.get('context_schema') if checkpoint is not None
                          else fit_context_schema(train_contexts))
        if context_schema is None:
            raise ValueError('The checkpoint has no context encoder; start a fresh context training run')
    subsets = {split: [row for row in rows if row['split'] == split] for split in SPLITS}
    if any(not values for values in subsets.values()):
        raise ValueError('Training, validation and test CSVs must all be nonempty')
    train_counts = np.bincount([row['label_index'] for row in subsets['train']], minlength=len(class_names))
    absent = [name for name, count in zip(class_names, train_counts) if count == 0]
    if absent:
        raise ValueError(f'Configured classes missing from train.csv: {absent}')
    input_length = model_input_length(model_family, valid_frames=valid_frames)
    identity = data_identity(data_dir, rows, class_names, valid_frames)
    summary_path = data_dir/'dataset_summary.json'
    summary = json.loads(summary_path.read_text(encoding='utf-8-sig')) if summary_path.is_file() else {}
    if not isinstance(summary, dict):
        summary = {}
    identity_bytes = json.dumps(identity, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')
    dataset_version = str(summary.get('dataset_version') or
                          'identity-sha256:' + hashlib.sha256(identity_bytes).hexdigest())
    if checkpoint is not None:
        if checkpoint.get('class_names') != class_names or checkpoint.get('num_classes') != len(class_names):
            raise ValueError('Resume class names, order or count differs from the selected quality targets')
        if previous['data_identity'] != identity:
            raise ValueError('Resume data identity changed: selected rows, labels, context, split membership or WAV files differ')
        config = ModelConfig(**checkpoint['model_config'])
        if config.sequence_length != input_length or config.input_channels != 2:
            raise ValueError('Resume model configuration does not match complete-signal inputs')
        if (model_family == 'LSTM-VAE' and args.lstm_frame_size is not None
                and args.lstm_frame_size != config.frame_size):
            raise ValueError('Resume frame_size differs from the checkpoint. Framing changes the model architecture; start a new run without --resume.')
        normalizer = deepcopy(checkpoint['normalizer'])
    else:
        config_values = dict(sequence_length=input_length, input_channels=2, latent_dim=16,
                             logvar_min=-10., logvar_max=10.)
        if model_family == 'LSTM-VAE':
            config_values['frame_size'] = args.lstm_frame_size if args.lstm_frame_size is not None else 441
        config = ModelConfig(**config_values)
        normalizer = fit_normalizer(data_dir, subsets['train'])
    completed_epoch = int(previous['completed_epoch']) if previous is not None else 0
    if settings['epochs'] < completed_epoch:
        raise ValueError(f'Target --epochs must be at least completed epoch {completed_epoch}')
    metadata = {}
    if settings['predict_overrides']:
        metadata['override_target_excluded_windows'] = len(override_excluded)
        metadata['override_target_excluded_sample_ids'] = [
            item['sample_id'] for item in override_excluded[:50]
        ]
    if recorded_quality:
        metadata['synthetic_only'] = False
        metadata['label_semantics'] = 'Categories represent the recorded operator quality scores for machining windows.'
        metadata['label_mapping_authority'] = 'Recorded quality_score of original cutting windows in segments.csv'
        metadata['quality_class_map'] = {
            str(index): name for index, name in enumerate((
                'Unclassified', 'Non-conforming', 'Deficient', 'Conforming',
                'Good', 'Excellent', 'Off', 'Empty',
            ))
        }
    elif summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding='utf-8-sig'))
        for key in ('synthetic_only', 'label_semantics'):
            if key in summary:
                metadata[key] = summary[key]
        if 'label_semantics' in metadata:
            metadata['generation_label_semantics'] = metadata['label_semantics']
    if not recorded_quality:
        metadata['label_mapping_authority'] = 'Current labels.json and split CSV label/label_index; generation-time labels are not training targets'
    context_dim = context_size(context_schema) if context_schema is not None else 0
    model_input = ('Full raw stereo waveform and synchronized CNC context; outputs are quality classification '
                   'plus spindle/feed override regression targets'
                   if settings['predict_overrides'] else
                   'Full raw stereo waveform and synchronized CNC context'
                   if context_dim else 'Full raw stereo waveform only; no label-generation parameters or metadata features')
    if model_family == 'LSTM-VAE':
        metadata.update(lstm_frame_size=config.frame_size, recurrent_steps=config.recurrent_steps,
                        lstm_frame_padding_frames=config.recurrent_steps*config.frame_size-input_length,
                        framing_preserves_all_samples=True)
    output = prepare_run_directory(args.output_dir, model_family, 'classification')
    torch.set_num_threads(settings['threads'])
    device = resolve_device(settings['device'])
    # A single large class must not dominate the quality head.  Square-root
    # inverse-frequency weighting is intentionally softer than full inverse
    # frequency weighting, which would overfit the rare classes after only a
    # few observations.  The weights are normalized around one for stable
    # learning-rate behavior.
    class_weight_values = np.sqrt(train_counts.sum() / np.maximum(train_counts, 1))
    class_weight_values = class_weight_values / class_weight_values.mean()
    class_weights = torch.as_tensor(class_weight_values, dtype=torch.float32, device=device)
    random.seed(settings['seed']); np.random.seed(settings['seed']); torch.manual_seed(settings['seed'])
    model_options = {'context_dim': context_dim, 'predict_overrides': settings['predict_overrides']} if context_dim else {
        'predict_overrides': settings['predict_overrides']
    }
    model = StateClassifier(config, num_classes=len(class_names), **model_options).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['learning_rate'], weight_decay=1e-4)
    generators = {split: torch.Generator().manual_seed(settings['seed']+index) for index, split in enumerate(SPLITS)}
    datasets = {}
    for split, subset in subsets.items():
        vectors = [encode_context(row['context'], context_schema) for row in subset] if context_dim else None
        targets = [row['override_targets'] for row in subset] if settings['predict_overrides'] else None
        datasets[split] = RawFourClassDataset(data_dir, subset, normalizer, input_length,
                                              valid_frames=valid_frames, class_names=class_names,
                                              context_vectors=vectors, override_targets=targets)
    loaders = {split: DataLoader(dataset, batch_size=settings['batch_size'], shuffle=(split == 'train'),
                                  generator=generators[split], num_workers=0)
               for split, dataset in datasets.items()}
    if previous is not None:
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(previous['optimizer_state_dict'])
        history = deepcopy(previous['history']); evaluations = deepcopy(previous['evaluations'])
        restore_history_metrics(history, evaluations)
        best_metric, best_epoch = previous['best_metric'], previous['best_epoch']
        best_state = deepcopy(previous['best_model_state_dict'])
        total_training_seconds = float(previous.get('training_seconds', 0))
    else:
        history = []; evaluations = []; best_metric = None; best_epoch = None; best_state = None
        total_training_seconds = 0.
    start_epoch = completed_epoch

    def payload(epoch, model_state=None, with_training_state=True):
        value = {'format_version': 1, 'task': 'classification', 'model_family': model_family,
                 'model_config': asdict(config), 'sample_rate': SAMPLE_RATE, 'valid_frames': valid_frames,
                 'input_length': input_length, 'class_names': class_names, 'num_classes': len(class_names),
                 'normalizer': deepcopy(normalizer), 'normalizer_fitted_to': 'train CSV only, complete valid frames',
                 'model_state_dict': clone_model_state(model) if model_state is None else model_state,
                 'checkpoint_epoch': epoch, 'scores_calibrated': False, 'device': str(device),
                 'context_schema': context_schema, 'quality_target': settings['quality_target'],
                 'predict_overrides': settings['predict_overrides'],
                  'targets_trained': ['qualityClassification'] + (
                      ['spindleOverridePercent', 'feedOverridePercent']
                      if settings['predict_overrides'] else []
                  ),
                  'dataset_version': dataset_version,
                  'dataset_manifest': 'data_manifest.json',
                  'context_contract': 'rtsp_stream' if context_dim else None,
                  'context_used': bool(context_dim),
                  'override_outputs_available': bool(settings['predict_overrides']),
                  'validated_with_real_data': False,
                  'validated_for_real_machine_faults': False,
                 'resumed_from': str(resume_path) if resume_path else None, **metadata}
        value['training_state'] = None
        if with_training_state:
            value['training_state'] = {
                'completed_epoch': epoch, 'optimizer_state_dict': optimizer.state_dict(),
                'rng_state': capture_rng_state(generators, device=device), 'history': history, 'evaluations': evaluations,
                'settings': dict(settings), 'data_identity': identity,
                'best_metric': best_metric, 'best_epoch': best_epoch, 'best_model_state_dict': best_state,
                'training_seconds': total_training_seconds,
            }
        return value

    atomic_json({**settings, 'resolved_device': str(device), 'task': 'classification', 'model_family': model_family,
                 'model_config': asdict(config), 'valid_frames': valid_frames, 'input_length': input_length,
                 'padding_frames': input_length-valid_frames, 'sample_rate': SAMPLE_RATE,
                 'class_names': class_names, 'num_classes': len(class_names),
                 'normalizer': normalizer, 'context_schema': context_schema, 'model_input': model_input,
                 'class_weights': class_weight_values.tolist(),
                 'predict_overrides': settings['predict_overrides'],
                 'model_selection': 'validation sample macro F1 only',
                 'resumed_from': str(resume_path) if resume_path else None, **metadata}, output/'training_config.json')
    atomic_json({str(index): name for index, name in enumerate(class_names)}, output/'labels.json')
    atomic_json(rows, output/'data_manifest.json')
    if best_state is not None:
        # Retain a complete historical best checkpoint when it is available.
        candidates = [resume_path.parent/'best.pt', resume_path.parent/'checkpoints'/f'epoch_{best_epoch:04d}.pt',
                      resume_path.parent/f'epoch_{best_epoch:04d}.pt']
        inherited = None
        for candidate in candidates:
            if not candidate.is_file():
                continue
            value = torch.load(candidate, map_location='cpu', weights_only=True)
            if (value.get('task') == 'classification' and value.get('model_family') == model_family
                    and value.get('class_names') == class_names and value.get('checkpoint_epoch') == best_epoch
                    and value.get('context_schema') == context_schema
                    and value.get('quality_target', 'csv') == settings['quality_target']
                    and bool(value.get('predict_overrides', False)) == bool(settings['predict_overrides'])
                    and value.get('normalizer') == normalizer
                    and asdict(ModelConfig(**value['model_config'])) == asdict(config)):
                inherited = value; break
        if inherited is None:
            inherited = payload(best_epoch, best_state, with_training_state=False)
            inherited['resume_capability'] = 'inference_only; full resume remains available from last.pt'
        atomic_torch_save(inherited, output/'best.pt')
    if previous is not None:
        restore_rng_state(previous['rng_state'], generators, device=device)
    atomic_torch_save(payload(completed_epoch), output/'last.pt')
    _save_history(output, history, evaluations)
    print(f'Model: {model_family}; Task: classification; Classes: {len(class_names)}', flush=True)
    print(f'Device: {device}', flush=True)
    print(f'Run directory: {output}', flush=True)
    print(f'Dataset: {data_dir}', flush=True)
    if settings['csv'] is not None:
        print(f'CSV: {settings["csv"]}', flush=True)
    print(f'Input: {valid_frames} raw frames at {SAMPLE_RATE} Hz; model length {input_length}; batch {settings["batch_size"]}', flush=True)
    if context_dim:
        print(f'Context: {context_dim} encoded features; quality target: {settings["quality_target"]}', flush=True)
    if model_family == 'LSTM-VAE':
        print(f'LSTM framing: {config.frame_size} sample frames per step '
              f'({1000*config.frame_size/SAMPLE_RATE:.3f} ms); recurrent steps: {config.recurrent_steps}', flush=True)
    if previous is not None:
        print(f'Full-state resume after epoch {completed_epoch}.', flush=True)
    try:
        for epoch in range(completed_epoch+1, settings['epochs']+1):
            started = time.perf_counter(); model.train()
            sums = {'loss': 0., 'ce_loss': 0., 'reconstruction_loss': 0., 'kl_loss': 0., 'override_loss': 0.}; count = 0
            for batch_index, (signal, labels, *extras) in enumerate(loaders['train'], start=1):
                signal, labels = signal.to(device), labels.to(device)
                inputs = {}
                if context_dim:
                    inputs['context'] = extras.pop(0).to(device)
                override_targets = extras.pop(0).to(device) if settings['predict_overrides'] and extras else None
                optimizer.zero_grad(set_to_none=True)
                values = joint_loss(
                    model(signal, reconstruct=settings['reconstruction_weight'] > 0, **inputs),
                    labels, signal, valid_frames, settings['reconstruction_weight'], settings['beta'],
                    override_targets=override_targets,
                    class_weights=class_weights,
                )
                if not torch.isfinite(values['loss']):
                    raise RuntimeError('Non-finite classification training loss')
                values['loss'].backward()
                clip_gradients(model.parameters(), settings['gradient_clip'])
                optimizer.step(); count += len(labels)
                for key in sums:
                    sums[key] += float(values[key].detach())*len(labels)
                if batch_index == 1 or batch_index % 50 == 0:
                    print(f'Epoch {epoch}/{settings["epochs"]}: batch {batch_index}/{len(loaders["train"])}; '
                          f'loss={sums["loss"]/count:.6g}; CE={sums["ce_loss"]/count:.6f}; '
                          f'MSE={sums["reconstruction_loss"]/count:.6g}; KL={sums["kl_loss"]/count:.6g}; '
                          f'Override={sums["override_loss"]/count:.6g}', flush=True)
            should_evaluate = epoch % settings['eval_every'] == 0 or epoch == settings['epochs']
            evaluate_kwargs = {
                'valid_frames': valid_frames,
                'reconstruction_weight': settings['reconstruction_weight'],
                'beta': settings['beta'],
                'class_weights': class_weights,
            }
            val = evaluate(model, loaders['val'], class_names, **evaluate_kwargs)[0] if should_evaluate else None
            test = (evaluate(model, loaders['test'], class_names, **evaluate_kwargs)[0]
                    if should_evaluate and settings['test_during_training'] else None)
            improved = val is not None and (best_metric is None or val['macro_f1'] > best_metric)
            if improved:
                best_metric, best_epoch = val['macro_f1'], epoch
                best_state = clone_model_state(model)
            total_training_seconds += time.perf_counter()-started
            row = {'epoch': epoch, **{f'train_{key}': value/count for key, value in sums.items()},
                   'val_accuracy': val['accuracy'] if val else None,
                   'val_macro_precision': val['macro_precision'] if val else None,
                   'val_macro_recall': val['macro_recall'] if val else None,
                   'val_macro_f1': val['macro_f1'] if val else None,
                   'val_loss': val['loss'] if val else None,
                   'val_ce_loss': val['ce_loss'] if val else None,
                   'val_reconstruction_loss': val['reconstruction_loss'] if val else None,
                   'val_kl_loss': val['kl_loss'] if val else None,
                   'val_override_loss': val['override_loss'] if val else None,
                   'test_accuracy': test['accuracy'] if test else None,
                   'test_macro_precision': test['macro_precision'] if test else None,
                   'test_macro_recall': test['macro_recall'] if test else None,
                   'test_macro_f1': test['macro_f1'] if test else None,
                   'test_loss': test['loss'] if test else None,
                   'test_ce_loss': test['ce_loss'] if test else None,
                   'test_reconstruction_loss': test['reconstruction_loss'] if test else None,
                   'test_kl_loss': test['kl_loss'] if test else None,
                   'test_override_loss': test['override_loss'] if test else None,
                   'validation_evaluated': val is not None, 'test_evaluated': test is not None}
            history.append(row)
            if should_evaluate:
                evaluations.append({'epoch': epoch, 'validation': val, 'test': test})
            completed_epoch = epoch
            saved = payload(completed_epoch)
            atomic_torch_save(saved, output/'last.pt')
            if should_evaluate:
                atomic_torch_save(saved, output/'checkpoints'/f'epoch_{epoch:04d}.pt')
            if improved:
                atomic_torch_save(saved, output/'best.pt')
            _save_history(output, history, evaluations)
            message = (f'{model_family}: loss={row["train_loss"]:.6g}; CE={row["train_ce_loss"]:.6f}; '
                       f'MSE={row["train_reconstruction_loss"]:.6g}; KL={row["train_kl_loss"]:.6g}')
            lines = [section_heading(f'Training | Epoch {epoch}/{settings["epochs"]}'), message]
            if val is not None:
                lines.extend([section_heading(f'Validation | Epoch {epoch}/{settings["epochs"]}'),
                              format_classification_metrics(val)])
            if test is not None:
                lines.extend([section_heading(f'Test | Epoch {epoch}/{settings["epochs"]}'),
                              format_classification_metrics(test)])
            lines.append(section_heading(f'End of Epoch {epoch}'))
            print('\n'.join(lines), flush=True)
        final = payload(completed_epoch)
        atomic_torch_save(final, output/'last.pt'); atomic_torch_save(final, output/'final.pt')
        if best_state is None:
            raise RuntimeError('No validation-selected checkpoint exists')
        model.load_state_dict(best_state)
        evaluate_kwargs = {
            'valid_frames': valid_frames,
            'reconstruction_weight': settings['reconstruction_weight'],
            'beta': settings['beta'],
            'class_weights': class_weights,
        }
        validation_result = evaluate(model, loaders['val'], class_names, **evaluate_kwargs)
        test_result = evaluate(model, loaders['test'], class_names, **evaluate_kwargs)
        validation_metrics = validation_result[0]
        test_metrics, test_truth, test_scores = test_result[:3]
        test_override_truth = test_result[3] if settings['predict_overrides'] else None
        test_override_predictions = test_result[4] if settings['predict_overrides'] else None
        baseline_class = int(train_counts.argmax())
        majority = classification_metrics(test_truth, np.full(len(test_truth), baseline_class), class_names)
        validation_calibration = confidence_calibration_metrics(
            validation_result[1], validation_result[2]
        )
        test_calibration = confidence_calibration_metrics(test_truth, test_scores)
        metrics = {'task': 'classification', 'model_family': model_family, 'device': str(device), 'class_names': class_names,
                   'num_classes': len(class_names), 'evaluation_checkpoint': str(output/'best.pt'),
                   'evaluation_weights': 'validation-selected best', 'evaluation_epoch': best_epoch,
                   'best_validation_macro_f1': best_metric, 'completed_epoch': completed_epoch,
                   'epochs_this_invocation': completed_epoch-start_epoch, 'training_seconds': total_training_seconds,
                   'validation': validation_metrics, 'test': test_metrics,
                   'calibration': {
                       'method': 'none',
                       'scores_calibrated': False,
                       'validation': validation_calibration,
                       'test': test_calibration,
                   },
                   'majority_baseline': {'class_id': baseline_class, 'metrics': majority},
                   'sample_counts': {split: len(subset) for split, subset in subsets.items()},
                   'label_counts': {split: np.bincount([row['label_index'] for row in subset], minlength=len(class_names)).tolist()
                                    for split, subset in subsets.items()},
                   'sample_rate': SAMPLE_RATE, 'valid_frames': valid_frames, 'input_length': input_length,
                   'padding_frames': input_length-valid_frames,
                   'class_weights': class_weight_values.tolist(),
                   'scores_calibrated': False, 'validated_for_real_machine_faults': False,
                   'final_checkpoint': str(output/'final.pt'), 'last_checkpoint': str(output/'last.pt'),
                   'model_input': model_input, 'quality_target': settings['quality_target'],
                   'with_context': settings['with_context'],
                   'predict_overrides': settings['predict_overrides'],
                   'test_selection_policy': 'Periodic test is observational only; best uses validation macro F1', **metadata}
        atomic_json(metrics, output/'metrics.json')
        # A checkpoint is self-describing even when it is copied away from its
        # run directory.  Keep the full report in the sidecar and a compact
        # immutable copy in every final/best checkpoint.
        for checkpoint_path in (output/'best.pt', output/'last.pt', output/'final.pt'):
            if checkpoint_path.is_file():
                checkpoint_value = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
                checkpoint_value['metrics'] = metrics
                atomic_torch_save(checkpoint_value, checkpoint_path)
        predictions = []
        for index, (source, truth, probabilities) in enumerate(zip(subsets['test'], test_truth, test_scores)):
            predicted = int(probabilities.argmax())
            row = {'sample_id': source['sample_id'], 'base_sample_id': source['base_sample_id'],
                'recording_id': source['recording_id'], 'source_recording_id': source['source_recording_id'],
                'wav_file': source['wav_file'], 'absolute_wav_file': str((data_dir/source['wav_file']).resolve()),
                'true_label_index': int(truth), 'true_label': class_names[int(truth)],
                'predicted_label_index': predicted, 'predicted_label': class_names[predicted],
                **{f'probability_class_{class_index}': float(value) for class_index, value in enumerate(probabilities)}}
            if settings['predict_overrides']:
                row.update({
                    'true_spindle_override_percent': float(test_override_truth[index, 0]),
                    'true_feed_override_percent': float(test_override_truth[index, 1]),
                    'predicted_spindle_override_percent': float(test_override_predictions[index, 0]),
                    'predicted_feed_override_percent': float(test_override_predictions[index, 1]),
                })
            predictions.append(row)
        _write_csv(output/'test_predictions.csv', predictions)
        best_lines = [
            section_heading(f'Best Checkpoint | Epoch {best_epoch}'),
            f'Selected by highest validation Macro F1={best_metric:.6f}',
            section_heading(f'Validation | Best Epoch {best_epoch}'),
            format_classification_metrics(validation_metrics),
            section_heading(f'Test | Best Epoch {best_epoch}'),
            format_classification_metrics(test_metrics),
            section_heading('End of Best Checkpoint Summary'),
        ]
        print('\n'.join(best_lines), flush=True)
        return 0
    except KeyboardInterrupt:
        saved = torch.load(output/'last.pt', map_location='cpu', weights_only=True)
        epoch = saved['training_state']['completed_epoch']
        atomic_json({'status': 'interrupted', 'last_completed_epoch': epoch,
                     'resume_checkpoint': str(output/'last.pt')}, output/'interruption.json')
        print(f'Training interrupted. Last completed epoch: {epoch}. Resume from {output / "last.pt"}', flush=True)
        return 130
