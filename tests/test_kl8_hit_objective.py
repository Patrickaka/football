"""Practical selection should reward frequent three-hit tickets over rare jackpots."""
import pytest

from src.kl8.stats import (
    _hit_rate_priority_score, _practical_validation_score,
    _prize_tier_thresholds, hypergeom_p_ge,
)


@pytest.mark.parametrize('pick', [5, 6])
def test_three_hit_consistency_beats_an_isolated_high_tier_hit(pick):
    baseline = {f'>={k}': hypergeom_p_ge(pick, k) for k in (3, 4, 5)}
    consistent = {'probabilities': {**baseline, '>=3': baseline['>=3'] * 1.3},
                  'theoretical_probs': baseline}
    rare = {'probabilities': {**baseline, '>=3': baseline['>=3'] * .8,
                              '>=5': baseline['>=5'] * 5},
            'theoretical_probs': baseline}
    play = f'select_{pick}'
    assert _hit_rate_priority_score(consistent, play)[0] == pytest.approx(.21)
    assert _practical_validation_score(consistent, play)[0] > _practical_validation_score(rare, play)[0]
    assert set(_hit_rate_priority_score(rare, play)[1]) == {'>=3', '>=4'}


def test_high_tier_activation_requirements_remain_separate():
    assert _prize_tier_thresholds('select_5') == ['>=4', '>=3']
    assert _prize_tier_thresholds('select_6') == ['>=5', '>=4']
