import json

import pytest

from Dataset.Preprocessing.quality_context import context_for_recording, read_context_timeline


def write(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')
    return path


def event(t, feed, spindle, changed):
    return {'timestamp_seconds': t, 'quality': 3, 'machine_state': 'machining',
            'parameters': {'FeedRate': {'AdjustmentPercent': feed},
                           'SpindleSpeed': {'AdjustmentPercent': spindle}},
            'parameter_changes': changed}


@pytest.mark.parametrize('name', ['contexts.json', 'metadata.json'])
def test_base_and_events_share_a_clock_and_only_marked_channels_change(tmp_path, name):
    initial = {'Operation': 'Milling', 'PartMaterial': 'Steel',
               'Parameters': {'FeedRate': {'AdjustmentPercent': 75}}}
    if name == 'metadata.json':
        base = {'Context': initial}
    else:
        base = {'time_reference': 'wav_seconds',
                'contexts': [{'timestamp_seconds': 0, 'context': initial}]}
    sidecar = write(tmp_path / name, base)
    playback = write(tmp_path / 'playback.json', {'AudioOffsetMs': 0})
    both = {'FeedRate': ['AdjustmentPercent'], 'SpindleSpeed': ['AdjustmentPercent']}
    events = write(tmp_path / 'events.json', {'time_reference': 'playback_seconds', 'annotations': [
        event(5, 85, 140, {'FeedRate': ['AdjustmentPercent'], 'SpindleSpeed': []}),
        event(0, 100, 105, both),
        event(6, 70, 70, {'FeedRate': [], 'SpindleSpeed': []}),
        event(10, None, 100, {'FeedRate': ['AdjustmentPercent']}),
    ]})
    for timeline in (context_for_recording(tmp_path), read_context_timeline(sidecar)):
        assert timeline.timestamps == (0, 5, 10)
        assert set(timeline.source_files) == {sidecar, events, playback}
        assert timeline.for_window(0, 5)['Parameters'] == {
            'FeedRate': {'AdjustmentPercent': 100}, 'SpindleSpeed': {'AdjustmentPercent': 105}}
        assert timeline.for_window(5, 10) == {
            'Parameters': {'FeedRate': {'AdjustmentPercent': 85}, 'SpindleSpeed': {'AdjustmentPercent': 105}},
            'Operation': 'Milling', 'PartMaterial': 'Steel'}
        last = timeline.for_window(10, 15)['Parameters']
        assert last == {'SpindleSpeed': {'AdjustmentPercent': 105}}
        assert 'FeedRate' not in timeline.for_window(4, 6)['Parameters']
    standalone = write(tmp_path/'manual.json', initial)
    assert read_context_timeline(standalone).for_window(5, 10)['Parameters'] == initial['Parameters']


def test_event_only_context_uses_known_values_and_rejects_unaligned_annotations(tmp_path):
    events = tmp_path / 'events.json'
    no_override = {'timestamp_seconds': 1, 'quality': 3}
    write(events, {'time_reference': 'unknown', 'annotations': [no_override]})
    assert context_for_recording(tmp_path).source_path is None
    change = {'timestamp_seconds': 2, 'parameters': {'FeedRate': {'AdjustmentPercent': 90}}}
    source = {'time_reference': 'playback_seconds', 'annotations': [no_override, change]}
    write(events, source)
    write(tmp_path / 'playback.json', {'AudioOffsetMs': 200})
    with pytest.raises(ValueError, match='resolved zero audio offset'):
        context_for_recording(tmp_path)
    write(events, {**source, 'time_reference': 'wav_seconds'})
    aligned = context_for_recording(tmp_path)
    assert aligned.source_path == events
    assert aligned.for_window(0, 2) == {}
    assert aligned.for_window(2, 7) == {'Parameters': {'FeedRate': {'AdjustmentPercent': 90}}}
