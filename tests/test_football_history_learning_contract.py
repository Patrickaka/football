"""History fitting must match the deployed outcome-preserving transform."""
from copy import deepcopy

import pytest

from src.domain.sports.football import calibration_history as history


@pytest.mark.parametrize('beta', [-.18, 0, .18])
def test_fitted_mean_matches_inference_with_skewed_outcome_weights(beta):
    distribution = {(0, 0): .1, (1, 1): .2, (1, 0): .3,
                    (3, 1): .2, (0, 1): .1, (1, 3): .1}
    weights = {'H': 1.1, 'D': .9, 'A': 1.05}
    fitted = history._mean_after_beta([(None, distribution, .7)], beta, weights)
    adjusted, meta = history.apply_history_calibration(list(distribution.items()), {
        'applied': True, 'goal_beta': beta, 'outcome_weights': weights,
    })
    assert meta['applied']
    assert fitted == pytest.approx(sum(sum(score) * p for score, p in adjusted))
    assert history._mean_after_beta([(None, distribution, .7)], beta) == pytest.approx(fitted)


def record(index):
    return {'match_id': str(index), 'created_at': f'2026-08-{index % 28 + 1:02d}',
            'settled': True, 'sync_status': 'synced', 'actual_score': '2-1',
            'predicted_scores': {'0-0': .2, '1-0': .3, '1-1': .3, '2-1': .2},
            'predicted_1x2': {'H': .5, 'D': .5, 'A': 0}, 'asian': 0,
            'total_line': 2.5, 'odds_snapshot': {'euro': {'close': {}}},
            'result_quality': {'grade': 'high', 'source': 'live_fid'}}


@pytest.mark.parametrize('changes', [
    {'exclude_from_calibration': True}, {'settled': False},
    {'sync_status': 'failed'}, {'sync_status': 'ignored'},
])
def test_rich_metadata_cannot_override_explicit_rejection(changes):
    rejected = {**record(99), **changes}
    assert history._quality_weight(rejected) == 0
    clean = [record(i) for i in range(80)]
    # Rejected rows must not consume recency positions or the sample floor.
    assert history.estimate_history_calibration(clean + [rejected] * 100) == history.estimate_history_calibration(clean)
    assert not history.estimate_history_calibration([rejected] * 100)['applied']


@pytest.mark.parametrize('probability', [float('nan'), float('inf'), -.1])
def test_invalid_probability_rejects_distribution_without_mutating_record(probability):
    sample = record(1)
    sample['predicted_scores']['0-0'] = probability
    original_keys = deepcopy(list(sample['predicted_scores']))
    assert history._normalized_scores(sample) == {}
    assert list(sample['predicted_scores']) == original_keys


def test_cross_season_diagnostic_never_fits_on_test_results():
    from unittest.mock import patch
    from scripts.diagnose.replay_football_history_learning import evaluate

    rows = [{'match_id': 'train', 'date': '2025-06-30', 'actual_score': '1-0', 'asian': 0},
            {'match_id': 'test', 'date': '2025-07-01', 'actual_score': '0-1', 'asian': 0}]
    matrix = {(0, 0): .2, (0, 1): .2, (1, 0): .4, (1, 1): .2}
    with patch.object(history, 'estimate_history_calibration', return_value={}) as fit:
        result = evaluate(rows, [matrix, matrix])
    assert result['training_n'] == 1
    assert result['test']['after']['n'] == 1
    assert result['release_qualified'] is False
    assert fit.call_count == 2
    for call in fit.call_args_list:
        assert [row['match_id'] for row in call.args[0]] == ['train']
