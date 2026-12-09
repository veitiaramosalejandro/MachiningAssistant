"""Check that recorded-grade training never consumes generated targets."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Dataset.Preprocessing import fourclass_data as data
from test_fourclass_data import make_dataset, write_combined


def _records(root):
    rows = make_dataset(root)
    for row, score in zip(rows, (3, 1, 3, 1)):
        row.update(label='Generated label', is_full_segment=True, is_synthetic_signal=False,
                   machine_state='machining', machine_state_status='annotated_constant',
                   quality_score=score, quality_status='annotated_constant')
    return rows


def test_recorded_grades_ignore_generated_labels_and_join_context(tmp_path):
    root = tmp_path/'dataset'
    rows = _records(root)
    write_combined(root/'segments.csv', [*rows, {**rows[0], 'is_synthetic_signal': True,
                   'quality_score': 99, 'wav_file': 'removed.wav'}])
    names, selected = data.load_recorded_quality(root, valid_frames=8)
    assert names == ['1', '3']
    assert [row['label'] for row in selected] == ['3', '1', '3', '1']
    normalizer = {'mean_pcm': [0., 0.], 'scale_pcm': [1., 1.]}
    vectors = np.arange(8, dtype=np.float32).reshape(4, 2)
    dataset = data.RawFourClassDataset(root, selected, normalizer, 8, valid_frames=8,
                                      class_names=names, context_vectors=vectors)
    signal, target, context = dataset[1]
    assert signal.shape == (8, 2)
    assert target.item() == 0
    np.testing.assert_array_equal(context.numpy(), vectors[1])


@pytest.mark.parametrize(('change', 'error'), [
    ({'quality_status': 'mixed'}, 'nonempty train/val/test'),
    ({'quality_score': 9}, 'absent from train'),
    ({'source_recording_id': 'source_train'}, 'across train/val/test'),
])
def test_recorded_grade_held_out_rows_must_be_usable_and_disjoint(tmp_path, change, error):
    root = tmp_path/'dataset'
    rows = _records(root)
    rows[-1].update(change)
    write_combined(root/'segments.csv', rows)
    with pytest.raises(ValueError, match=error):
        data.load_recorded_quality(root, valid_frames=8)
