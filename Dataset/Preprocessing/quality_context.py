"""Time-align and encode the CNC context for a complete audio window."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from copy import deepcopy
from dataclasses import dataclass
import json
import math
from pathlib import Path
import unicodedata

import numpy as np


NUMERIC_FIELDS = {
    'feed_adjustment_percent': ('Parameters', 'FeedRate', 'AdjustmentPercent'),
    'spindle_adjustment_percent': ('Parameters', 'SpindleSpeed', 'AdjustmentPercent'),
    'tool_diameter_mm': ('Tool', 'DiameterMm'),
    'tool_flutes': ('Tool', 'Flutes'),
}
CATEGORICAL_FIELDS = {
    'operation': ('Operation',),
    'part_material': ('PartMaterial',),
    'strategy': ('Strategy',),
    'tool_type': ('Tool', 'Type'),
}
ADJUSTMENTS = ('feed', 'spindle')
MIN_ADJUSTMENT_PERCENT = 70
MAX_ADJUSTMENT_PERCENT = 150


def _read_json(path):
    document = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(document, dict):
        raise ValueError(f'{path}: expected a JSON object')
    return document


def _number(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def _field(context, path):
    value = context
    for key in path:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def _numeric_value(context, name):
    value = _number(_field(context, NUMERIC_FIELDS[name]))
    if value is None:
        return None
    if name.endswith('_percent'):
        return value if MIN_ADJUSTMENT_PERCENT <= value <= MAX_ADJUSTMENT_PERCENT else None
    if value <= 0 or (name == 'tool_flutes' and not value.is_integer()):
        return None
    return value


def normalize_category(value):
    if not isinstance(value, str) or not value.strip():
        return None
    return unicodedata.normalize('NFC', ' '.join(value.split()).casefold())


def context_values(context):
    """Return observed settings for the result, independently of encoder masks."""
    values = {
        **{name: _field(context, path) for name, path in CATEGORICAL_FIELDS.items()},
        **{name: _numeric_value(context, name) for name in NUMERIC_FIELDS},
    }
    for channel in ADJUSTMENTS:
        field = f'{channel}_adjustment_percent'
        percent = _number(_field(context, NUMERIC_FIELDS[field]))
        if percent is None:
            status = _field(context, ('_window_adjustment_status', channel)) or 'missing'
        elif MIN_ADJUSTMENT_PERCENT <= percent <= MAX_ADJUSTMENT_PERCENT:
            status = 'recorded'
        else:
            status = 'outside_range'
        values[field] = percent
        values[f'{channel}_adjustment_status'] = status
    return values


def override_target_values(context):
    """Return raw override percentages for supervised regression targets.

    Feature encoding intentionally treats the normal operating range as
    70..150, but the socket contract allows model outputs from 0..150.  The
    training targets must therefore be read without applying the feature
    range filter; missing or out-of-contract values are rejected by the
    trainer instead of being fabricated.
    """
    return {
        'spindle_override_percent': _number(
            _field(context, NUMERIC_FIELDS['spindle_adjustment_percent'])
        ),
        'feed_override_percent': _number(
            _field(context, NUMERIC_FIELDS['feed_adjustment_percent'])
        ),
    }


def model_context_features(context):
    """Return context features with supervised override targets removed.

    ``AdjustmentPercent`` is the target of the multitask override heads.  The
    adjusted RPM/feed values are deterministic consequences of that target and
    must also be removed to prevent target leakage.  The original context is
    never mutated and remains available for audit/export.
    """
    if not isinstance(context, dict):
        raise ValueError('Expected a context object')
    result = deepcopy(context)
    parameters = result.get('Parameters')
    if not isinstance(parameters, dict):
        parameters = result.get('parameters')
    if not isinstance(parameters, dict):
        return result
    for group, adjusted_name in (
        ('SpindleSpeed', 'AdjustedRpm'),
        ('FeedRate', 'AdjustedMmPerMin'),
    ):
        current = parameters.get(group)
        if not isinstance(current, dict):
            current = parameters.get(group[:1].lower() + group[1:])
        if not isinstance(current, dict):
            continue
        current.pop('AdjustmentPercent', None)
        current.pop('adjustmentPercent', None)
        current.pop(adjusted_name, None)
        current.pop(adjusted_name[:1].lower() + adjusted_name[1:], None)
    return result


def _set_field(context, path, value):
    for key in path[:-1]:
        context = context.setdefault(key, {})
    context[path[-1]] = value


@dataclass(frozen=True)
class ContextTimeline:
    """Snapshots in seconds relative to the paired audio file."""

    timestamps: tuple[float, ...] = ()
    snapshots: tuple[dict, ...] = ()
    source_path: Path | None = None
    additional_source_paths: tuple[Path, ...] = ()

    @property
    def source_files(self):
        primary = (self.source_path,) if self.source_path is not None else ()
        return primary + self.additional_source_paths

    def _snapshots_for_window(self, start_s, end_s):
        start = _number(start_s)
        end = _number(end_s)
        if start is None or end is None or start < 0 or end <= start:
            raise ValueError('Expected a finite context window with 0 <= start < end')
        next_index = bisect_right(self.timestamps, start)
        initial = self.snapshots[next_index - 1] if next_index else {}
        return (initial,) + self.snapshots[next_index:bisect_left(self.timestamps, end)]

    @staticmethod
    def _stable_model_context(snapshots):
        output = {}
        for name, path in NUMERIC_FIELDS.items():
            value = _numeric_value(snapshots[0], name)
            if value is not None and all(_numeric_value(row, name) == value for row in snapshots[1:]):
                _set_field(output, path, value)
        for path in CATEGORICAL_FIELDS.values():
            value = _field(snapshots[0], path)
            category = normalize_category(value)
            if category is not None and all(normalize_category(_field(row, path)) == category for row in snapshots[1:]):
                _set_field(output, path, value.strip())
        return output

    def for_window(self, start_s, end_s):
        """Features and training identity for the half-open window [start_s, end_s)."""
        return self._stable_model_context(self._snapshots_for_window(start_s, end_s))

    def for_prediction_window(self, start_s, end_s):
        """Also preserve observed percentages and mark changes inside this window."""
        snapshots = self._snapshots_for_window(start_s, end_s)
        result = self._stable_model_context(snapshots)
        for channel in ADJUSTMENTS:
            path = NUMERIC_FIELDS[f'{channel}_adjustment_percent']
            values = {_number(_field(snapshot, path)) for snapshot in snapshots}
            known = values - {None}
            if len(known) == 1 and None not in values:
                _set_field(result, path, next(iter(known)))
            elif known:
                status = 'changed_within_window' if len(known) > 1 else 'partially_recorded'
                _set_field(result, ('_window_adjustment_status', channel), status)
        return result


def _static_context(path, context):
    if context is None:
        return ContextTimeline(source_path=path)
    if not isinstance(context, dict):
        raise ValueError(f'{path}: expected a context object')
    return ContextTimeline((0.,), (context,), path)


def _check_recording_clock(path, document):
    clock = document.get('time_reference')
    if clock not in ('playback_seconds', 'wav_seconds'):
        raise ValueError(f'{path}: timestamps must use playback_seconds or wav_seconds')
    playback_path = path.with_name('playback.json')
    if clock == 'playback_seconds' and playback_path.is_file():
        offset = _number(_read_json(playback_path).get('AudioOffsetMs', 0))
        if offset != 0:
            raise ValueError(f'{path}: playback timestamps require a resolved zero audio offset')
    if type(document.get('schema_version', 1)) is not int or document.get('schema_version', 1) != 1:
        raise ValueError(f'{path}: unsupported schema version')
    return (playback_path.resolve(),) if clock == 'playback_seconds' and playback_path.is_file() else ()


def _read_base_context(path):
    document = _read_json(path)
    if 'contexts' not in document:
        if 'Context' not in document and ('annotations' in document or 'time_reference' in document):
            raise ValueError(f'{path}: expected a context snapshot or contexts timeline')
        if path.name == 'metadata.json' and 'Context' not in document:
            return ContextTimeline(additional_source_paths=(path,))
        return _static_context(path, document.get('Context', document))
    clock_files = _check_recording_clock(path, document)
    entries = document['contexts']
    if not isinstance(entries, list):
        raise ValueError(f'{path}: contexts must be a list')
    snapshots = {}
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get('context'), dict):
            raise ValueError(f'{path}: each context snapshot must contain a context object')
        timestamp = _number(entry.get('timestamp_seconds'))
        if timestamp is None or timestamp < 0:
            raise ValueError(f'{path}: each context timestamp must be finite and nonnegative')
        if timestamp in snapshots:
            raise ValueError(f'{path}: duplicate context timestamp {timestamp}')
        snapshots[timestamp] = entry['context']
    timestamps = tuple(sorted(snapshots))
    return ContextTimeline(timestamps, tuple(snapshots[t] for t in timestamps), path, clock_files)


def _adjustment_patch(event, path):
    """Only include marked adjustments, or known values in an unflagged snapshot."""
    parameters = event.get('parameters') or {}
    changes = event.get('parameter_changes')
    if not isinstance(parameters, dict) or (changes is not None and not isinstance(changes, dict)):
        raise ValueError(f'{path}: expected parameter objects')
    patch = {}
    for channel in ('FeedRate', 'SpindleSpeed'):
        values = parameters.get(channel)
        if changes is not None:
            fields = changes.get(channel, [])
            if not isinstance(fields, list):
                raise ValueError(f'{path}: expected a list of changed fields for {channel}')
            if 'AdjustmentPercent' not in fields:
                continue
            if not isinstance(values, dict) or 'AdjustmentPercent' not in values:
                raise ValueError(f'{path}: missing changed {channel}.AdjustmentPercent')
        elif not isinstance(values, dict) or values.get('AdjustmentPercent') is None:
            continue
        value = values['AdjustmentPercent']
        if value is not None and _number(value) is None:
            raise ValueError(f'{path}: expected a finite {channel}.AdjustmentPercent or null')
        patch[channel] = value
    return patch


def _merge_adjustment_events(base, path):
    """Merge recorded adjustments using annotation time on the audio playback clock."""
    if not path.is_file():
        return base
    document = _read_json(path)
    entries = document.get('annotations', [])
    if not isinstance(entries, list):
        raise ValueError(f'{path}: annotations must be a list')
    patches = {}
    for event in entries:
        if not isinstance(event, dict):
            raise ValueError(f'{path}: expected an annotation object')
        patch = _adjustment_patch(event, path)
        if not patch:
            continue
        timestamp = _number(event.get('timestamp_seconds'))
        if timestamp is None or timestamp < 0:
            raise ValueError(f'{path}: adjustment timestamp must be finite and nonnegative')
        patches.setdefault(timestamp, {}).update(patch)
    if not patches:
        return ContextTimeline(base.timestamps, base.snapshots, base.source_path,
                               (*base.additional_source_paths, path.resolve()))
    clock_files = _check_recording_clock(path, document)
    base_snapshots = dict(zip(base.timestamps, base.snapshots))
    timestamps = tuple(sorted(base_snapshots.keys() | patches.keys()))
    snapshots = []
    current = {}
    for timestamp in timestamps:
        # A context entry supplies a complete snapshot. Apply a simultaneous
        # annotated parameter change afterwards, without mutating earlier snapshots.
        current = base_snapshots.get(timestamp, current)
        if timestamp in patches:
            parameters = dict(current.get('Parameters') or {})
            for channel, percent in patches[timestamp].items():
                parameters[channel] = {**(parameters.get(channel) or {}), 'AdjustmentPercent': percent}
            current = {**current, 'Parameters': parameters}
        snapshots.append(current)
    primary = base.source_path or path.resolve()
    extra = (*base.additional_source_paths, *clock_files)
    if base.source_path is not None:
        extra += (path.resolve(),)
    return ContextTimeline(timestamps, tuple(snapshots), primary, tuple(dict.fromkeys(extra)))


def read_context_timeline(path):
    """Read a static context or timeline; recording sidecars include adjacent events."""
    path = Path(path).resolve()
    base = _read_base_context(path)
    if path.name in ('contexts.json', 'metadata.json'):
        return _merge_adjustment_events(base, path.with_name('events.json'))
    return base


def context_for_recording(folder):
    """Load the recording context and parameter annotations on a common time axis."""
    folder = Path(folder)
    for name in ('contexts.json', 'metadata.json'):
        path = folder / name
        if path.is_file():
            return read_context_timeline(path)
    return _merge_adjustment_events(ContextTimeline(), folder / 'events.json')


def fit_context_schema(contexts):
    """Fit the context encoder using only contexts from the training split."""
    contexts = list(contexts)
    numeric = {}
    for name in NUMERIC_FIELDS:
        values = [value for row in contexts if (value := _numeric_value(row, name)) is not None]
        mean = float(np.mean(values)) if values else 0.
        scale = float(np.std(values)) if values else 0.
        numeric[name] = {'mean': mean, 'scale': scale if scale > 1e-8 else 1.}
    categories = {}
    for name, path in CATEGORICAL_FIELDS.items():
        categories[name] = sorted({value for row in contexts if (value := normalize_category(_field(row, path))) is not None})
    return {'version': 1, 'numeric': numeric, 'categorical': categories}


def context_size(schema):
    """Check the serialized encoder and return its output dimension."""
    if not isinstance(schema, dict) or type(schema.get('version')) is not int or schema['version'] != 1:
        raise ValueError('Unsupported context encoder schema')
    numeric = schema.get('numeric')
    categories = schema.get('categorical')
    if not isinstance(numeric, dict) or numeric.keys() != NUMERIC_FIELDS.keys():
        raise ValueError('Context encoder has invalid numeric fields')
    if not isinstance(categories, dict) or categories.keys() != CATEGORICAL_FIELDS.keys():
        raise ValueError('Context encoder has invalid categorical fields')
    for name, stats in numeric.items():
        if not isinstance(stats, dict):
            raise ValueError(f'Invalid context encoder statistics for {name}')
        mean = _number(stats.get('mean'))
        scale = _number(stats.get('scale'))
        if mean is None or scale is None or scale <= 0:
            raise ValueError(f'Invalid context encoder statistics for {name}')
    size = 2 * len(NUMERIC_FIELDS)
    for name, values in categories.items():
        if not isinstance(values, list) or any(normalize_category(value) != value or value is None for value in values):
            raise ValueError(f'Invalid context encoder vocabulary for {name}')
        if len(values) != len(set(values)):
            raise ValueError(f'Duplicate context encoder categories for {name}')
        size += len(values) + 2
    return size


def encode_context(context, schema):
    """Return float32 values with numeric masks and categorical missing/unknown bins."""
    if not isinstance(context, dict):
        raise ValueError('Expected a context object')
    encoded = np.zeros(context_size(schema), dtype=np.float32)
    offset = 0
    for name in NUMERIC_FIELDS:
        value = _numeric_value(context, name)
        if value is not None:
            stats = schema['numeric'][name]
            encoded[offset] = (value - stats['mean']) / stats['scale']
            encoded[offset + 1] = 1.
        offset += 2
    for name, path in CATEGORICAL_FIELDS.items():
        value = normalize_category(_field(context, path))
        known = schema['categorical'][name]
        if value is None:
            index = 0
        elif value in known:
            index = 2 + known.index(value)
        else:
            index = 1
        encoded[offset + index] = 1.
        offset += len(known) + 2
    return encoded
