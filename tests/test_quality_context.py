import json

import numpy as np
import pytest

from Dataset.Preprocessing.quality_context import (
    context_for_recording,
    context_size,
    context_values,
    encode_context,
    fit_context_schema,
    model_context_features,
    override_target_values,
    read_context_timeline,
)


def _context(feed=100, operation='Milling', diameter=12):
    return {
        'Parameters': {'FeedRate': {'AdjustmentPercent': feed},
                       'SpindleSpeed': {'AdjustmentPercent': 100}},
        'Operation': operation,
        'Tool': {'DiameterMm': diameter, 'Flutes': 5},
        'quality': 3,
    }


def test_context_clock_window_keeps_only_stable_features(tmp_path):
    path = tmp_path / 'contexts.json'
    path.write_text(json.dumps({'time_reference': 'playback_seconds', 'contexts': [
        {'timestamp_seconds': 1, 'context': _context()},
        {'timestamp_seconds': 5, 'context': _context(90)},
    ]}))
    timeline = read_context_timeline(path)
    assert timeline.for_window(0, 5) == {}
    assert timeline.for_window(1, 5)['Parameters']['FeedRate']['AdjustmentPercent'] == 100
    assert timeline.for_window(5, 10)['Parameters']['FeedRate']['AdjustmentPercent'] == 90
    mixed = timeline.for_window(1, 6)
    assert mixed['Parameters'] == {'SpindleSpeed': {'AdjustmentPercent': 100}}
    assert mixed['Operation'] == 'Milling'
    assert 'quality' not in mixed
    (tmp_path / 'playback.json').write_text('{"AudioOffsetMs": 20}')
    with pytest.raises(ValueError, match='resolved zero audio offset'):
        read_context_timeline(path)


def test_recording_prefers_contexts_and_only_reads_legacy_context(tmp_path):
    assert context_for_recording(tmp_path).source_path is None
    metadata = tmp_path / 'metadata.json'
    metadata.write_text(json.dumps({'Context': _context(operation='legacy')}))
    assert context_for_recording(tmp_path).for_window(0, 5)['Operation'] == 'legacy'
    sidecar = tmp_path / 'contexts.json'
    sidecar.write_text(json.dumps({'time_reference': 'wav_seconds', 'contexts': []}))
    timeline = context_for_recording(tmp_path)
    assert timeline.source_path == sidecar.resolve()
    assert timeline.for_window(0, 5) == {}


def test_readback_distinguishes_recorded_percentages_changes_and_missing_data(tmp_path):
    path = tmp_path / 'contexts.json'
    path.write_text(json.dumps({'time_reference': 'wav_seconds', 'contexts': [
        {'timestamp_seconds': 1, 'context': _context(0)},
        {'timestamp_seconds': 5, 'context': _context(60.6153)},
        {'timestamp_seconds': 10, 'context': _context(100)},
    ]}))
    timeline = read_context_timeline(path)
    schema = fit_context_schema([_context()])
    for start, end, recorded in [(1, 5, 0), (5, 10, 60.6153)]:
        window = timeline.for_prediction_window(start, end)
        values = context_values(window)
        assert values['feed_adjustment_percent'] == recorded
        assert values['feed_adjustment_status'] == 'outside_range'
        assert values['spindle_adjustment_status'] == 'recorded'
        assert 'FeedRate' not in timeline.for_window(start, end)['Parameters']
        np.testing.assert_array_equal(encode_context(window, schema)[:4], [0, 0, 0, 1])

    changed = context_values(timeline.for_prediction_window(8, 12))
    assert changed['feed_adjustment_status'] == 'changed_within_window'
    assert changed['feed_adjustment_percent'] is None
    assert changed['spindle_adjustment_percent'] == 100
    assert changed['spindle_adjustment_status'] == 'recorded'
    assert context_values(timeline.for_prediction_window(10, 15))['feed_adjustment_percent'] == 100
    assert context_values(timeline.for_prediction_window(0, 1))['feed_adjustment_status'] == 'missing'
    partial = context_values(timeline.for_prediction_window(0, 5))
    assert partial['feed_adjustment_percent'] is None
    assert partial['feed_adjustment_status'] == 'partially_recorded'


def test_encoder_preserves_unknown_and_missing_values_after_serialization():
    train = [_context(100, diameter=12), _context(120, diameter=16)]
    schema = json.loads(json.dumps(fit_context_schema(train)))
    valid = encode_context(_context(120, operation='MILLING', diameter=16), schema)
    invalid = encode_context(_context(0, operation='Turning', diameter=None), schema)
    missing = encode_context({}, schema)
    assert valid.dtype == np.float32
    assert valid.shape == invalid.shape == missing.shape == (context_size(schema),)
    np.testing.assert_array_equal(valid[:8], [1, 1, 0, 1, 1, 1, 0, 1])
    np.testing.assert_array_equal(invalid[:8], [0, 0, 0, 1, 0, 0, 0, 1])
    np.testing.assert_array_equal(valid[8:11], [0, 0, 1])
    np.testing.assert_array_equal(invalid[8:11], [0, 1, 0])
    np.testing.assert_array_equal(missing[8:11], [1, 0, 0])


def test_model_context_features_remove_override_targets_and_derived_values():
    original = {
        'Parameters': {
            'SpindleSpeed': {'ProgrammedRpm': 1700, 'AdjustmentPercent': 79, 'AdjustedRpm': 1343},
            'FeedRate': {'ProgrammedMmPerMin': 1400, 'AdjustmentPercent': 73, 'AdjustedMmPerMin': 1022},
        },
        'Tool': {'DiameterMm': 12},
    }

    features = model_context_features(original)

    assert features['Parameters']['SpindleSpeed'] == {'ProgrammedRpm': 1700}
    assert features['Parameters']['FeedRate'] == {'ProgrammedMmPerMin': 1400}
    assert original['Parameters']['SpindleSpeed']['AdjustmentPercent'] == 79


def test_override_targets_use_socket_output_range_not_feature_range():
    context = _context(feed=64)
    assert override_target_values(context) == {
        'spindle_override_percent': 100.0,
        'feed_override_percent': 64.0,
    }
