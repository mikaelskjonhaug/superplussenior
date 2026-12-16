import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant
from scipy.stats import t


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/cleaned/notebook/stop_sidewalk_matches.csv'
OUTPUT = ROOT / 'outputs/sidewalk-frequency-results.json'
DRAWS = 19_999
SEED = 20261212
CATEGORIES = ['both sides', 'side-specific record', 'unknown', 'unmatched']


def grid(stops, offset):
    lat = stops['stop_lat'].to_numpy()
    lon = stops['stop_lon'].to_numpy()
    x = 111.32 * np.cos(np.radians(lat.mean())) * (lon - lon.min())
    y = 110.574 * (lat - lat.min())
    cells = np.floor(np.column_stack((x, y)) / 2 + offset).astype(int)
    return np.unique(cells, axis=0, return_inverse=True)[1]


def cluster_test(y, both, groups):
    cells = both.astype(int)
    _, group = np.unique(groups, return_inverse=True)
    g = len(np.unique(group))
    if g < 2 or len(y) < 3:
        raise ValueError('Clustered inference requires at least two clusters and three stops')
    n = np.zeros((g, 2), dtype=int)
    total = np.zeros((g, 2))
    np.add.at(n, (group, cells), 1)
    np.add.at(total, (group, cells), y)
    group_sizes = n.sum(axis=0)
    means = total.sum(axis=0) / group_sizes
    contrast = np.array([-1, 1])
    estimate = float(means @ contrast)
    correction = g / (g - 1) * (len(y) - 1) / (len(y) - 2)

    unrestricted = total - n * means
    scores = unrestricted @ (contrast / group_sizes)
    se = np.sqrt(correction * (scores @ scores))
    model = OLS(y, add_constant(cells)).fit(
        cov_type='cluster', cov_kwds={'groups': group}, use_t=True,
    )
    np.testing.assert_allclose([estimate, se], [model.params[1], model.bse[1]])
    radius = t.ppf(.975, df=g - 1) * se

    restricted = total - n * y.mean()
    weights = np.random.default_rng(SEED).choice([-1., 1.], size=(DRAWS, g))
    bootstrap_means = (weights @ restricted) / group_sizes
    bootstrap_residual = weights[:, :, None] * restricted - bootstrap_means[:, None, :] * n
    bootstrap_scores = bootstrap_residual @ (contrast / group_sizes)
    bootstrap_se = np.sqrt(correction * np.square(bootstrap_scores).sum(axis=1))
    bootstrap_effect = bootstrap_means @ contrast
    if se <= 0 or np.any(bootstrap_se <= 0):
        raise ValueError('The comparison produced a zero standard error')
    resampled = np.abs(bootstrap_effect / bootstrap_se)

    fake_y = y.mean() + weights[0, group] * (y - y.mean())
    fake_model = OLS(fake_y, add_constant(cells)).fit(
        cov_type='cluster', cov_kwds={'groups': group}, use_t=True,
    )
    np.testing.assert_allclose([bootstrap_effect[0], bootstrap_se[0]], [fake_model.params[1], fake_model.bse[1]])
    p_boot = (1 + np.count_nonzero(resampled >= abs(estimate / se))) / (DRAWS + 1)
    return {'estimate': estimate, 'lo': estimate - radius, 'hi': estimate + radius,
            'p_wild': float(p_boot), 'p_asymptotic': float(model.pvalues[1]), 'clusters': g}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, default=SOURCE, help='Prepared stop-level sidewalk CSV.')
    parser.add_argument('--output', type=Path, default=OUTPUT, help='Path for the results JSON.')
    args = parser.parse_args()

    stops = pd.read_csv(args.input, dtype={'tract_geoid': str, 'stop_id': str})
    stops['is_frequent'] = stops['is_15_minute_service']
    required = ['stop_id', 'stop_lat', 'stop_lon', 'buses_per_hour', 'is_frequent', 'tract_geoid', 'sidewalk_record']
    if stops[required].isna().any().any() or not stops['stop_id'].is_unique:
        raise ValueError('Expected one complete row per stop')
    categories = set(stops['sidewalk_record'])
    if not set(CATEGORIES[:2]) <= categories <= set(CATEGORIES):
        raise ValueError('Expected both known sidewalk categories and recognized record labels')
    if not stops['is_frequent'].eq(stops['buses_per_hour'].ge(4)).all():
        raise ValueError('Frequency flags must agree with the four-buses-per-hour cutoff')
    summary = []
    for key in CATEGORIES:
        selected = stops.loc[stops['sidewalk_record'] == key]
        summary.append({'record': key, 'stops': len(selected), 'frequent': int(selected['is_frequent'].sum()),
                        'mean_buses': None if selected.empty else float(selected['buses_per_hour'].mean())})

    known = stops['sidewalk_record'].isin(CATEGORIES[:2])
    data = stops.loc[known]
    both = data['sidewalk_record'].eq('both sides').to_numpy()
    partitions = {'2 km blocks': grid(stops, 0)[known], 'Shifted 2 km blocks': grid(stops, .5)[known],
                  'Census tracts': data['tract_geoid'].to_numpy()}
    outcome_tests = {}
    for outcome in ['is_frequent', 'buses_per_hour']:
        outcome_tests[outcome] = {key: cluster_test(data[outcome].to_numpy(float), both, groups)
                                  for key, groups in partitions.items()}
    payload = {'summary': summary, 'n_total': len(stops), 'n_known': len(data), 'tests': outcome_tests,
               'draws': DRAWS, 'seed': SEED}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(f'Wrote sidewalk frequency inference to {args.output}')


if __name__ == '__main__':
    main()
