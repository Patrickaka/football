"""Frozen cross-season history-calibration diagnostic; no production writes.

This evaluates one correction stage using non-closing CSV prices. It is not
an immutable prematch audit or a replay of the complete production pipeline.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.diagnose.replay_football_score_learning import load_csv_rows, baseline_matrix
from src.domain.sports.football import calibration_history as calibration
from src.domain.sports.football.prediction_evaluation import score_metrics

TRAINING_CUTOFF = '2025-07-01'


def legacy_mean(rows, beta, outcome_weights=None):
    """Freeze the old global-normalization objective as a diagnostic control."""
    weights = outcome_weights or dict.fromkeys('HDA', 1.0)
    weighted_mean = weight_sum = 0.0
    for _, distribution, sample_weight in rows:
        adjusted = {
            score: probability * math.exp(beta * sum(score))
            * weights.get(calibration._outcome(score), 1.0)
            for score, probability in distribution.items()
        }
        total = sum(adjusted.values())
        if total > 0:
            weighted_mean += sum(sum(score) * p for score, p in adjusted.items()) / total * sample_weight
            weight_sum += sample_weight
    return weighted_mean / weight_sum if weight_sum else 0.0


def build_matrix(row):
    # Outcome labels must never reach market fitting, including worker inputs.
    return baseline_matrix(row)


def summarize(rows):
    metrics = ('hit_top1', 'hit_top3', 'hit_top5', 'score_logloss', 'score_brier')
    return {'n': len(rows), **{
        key: sum(row[key] for row in rows) / len(rows) if rows else None
        for key in metrics
    }}


def evaluate(rows, matrices):
    if len(rows) != len(matrices):
        raise ValueError('one matrix is required for every match')
    training = []
    for row, matrix in zip(rows, matrices):
        if row['date'] >= TRAINING_CUTOFF:
            continue
        training.append({
            'match_id': row['match_id'], 'created_at': row['date'],
            'actual_score': row['actual_score'], 'settled': True, 'sync_status': 'synced',
            'predicted_scores': {f'{h}-{a}': p for (h, a), p in matrix.items()},
            'predicted_1x2': dict.fromkeys('HDA', 1 / 3),
            'asian': row['asian'], 'total_line': 2.5,
            'odds_snapshot': {'source': 'csv'},
            'result_quality': {'grade': 'high', 'source': 'csv'},
        })
    revised = calibration.estimate_history_calibration(training)
    with patch.object(calibration, '_mean_after_beta', legacy_mean):
        previous = calibration.estimate_history_calibration(training)
    metrics = {name: [] for name in ('baseline', 'before', 'after')}
    for row, matrix in zip(rows, matrices):
        if row['date'] < TRAINING_CUTOFF:
            continue
        for name, profile in (('baseline', {}), ('before', previous), ('after', revised)):
            adjusted, _ = calibration.apply_history_calibration(list(matrix.items()), profile)
            metrics[name].append(score_metrics(
                {f'{h}-{a}': p for (h, a), p in adjusted}, row['actual_score']))
    return {
        'scope': 'Frozen chronological CSV calibration-stage diagnostic; not a full production replay or verified prematch audit.',
        'training_cutoff': TRAINING_CUTOFF, 'training_n': len(training),
        'old_profile': previous, 'new_profile': revised,
        'test': {name: summarize(values) for name, values in metrics.items()},
        'release_qualified': False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--output', type=Path, default=ROOT / 'reports/football_history_learning_audit.json')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    rows, audit = load_csv_rows(args.data_dir)
    inputs = [{key: value for key, value in row.items() if key != 'actual_score'} for row in rows]
    matrices = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, matrix in enumerate(pool.map(build_matrix, inputs, chunksize=20), 1):
            matrices.append(matrix)
            if index % 500 == 0:
                print(f'Built {index}/{len(rows)} matrices', flush=True)
    report = {**evaluate(rows, matrices), 'data': audit}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(report['test']), flush=True)


if __name__ == '__main__':
    main()
