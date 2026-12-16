import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from statsmodels.stats.multitest import multipletests


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / 'data/cleaned/notebook'
OUTPUT = ROOT / 'outputs/visualizations/tract_ks_kl/tract-ks-paired-inference.csv'
GEOID = 'tract_geoid'
DRAWS = 49_999
SEED = 20261214


def politis_white_block_length(values):
    eps = np.asarray(values, dtype=float)
    eps = eps - eps.mean()
    nobs = len(eps)
    b_max = np.ceil(min(3 * np.sqrt(nobs), nobs / 3))
    kn = max(5, int(np.log10(nobs)))
    m_max = int(np.ceil(np.sqrt(nobs))) + kn
    critical = 2 * np.sqrt(np.log10(nobs) / nobs)
    acv = np.zeros(m_max + 1)
    abs_acorr = np.zeros(m_max + 1)
    opt_m = None
    for i in range(m_max + 1):
        v1 = eps[i + 1:] @ eps[i + 1:]
        v2 = eps[:-(i + 1)] @ eps[:-(i + 1)]
        cross = eps[i:] @ eps[:nobs - i]
        acv[i] = cross / nobs
        abs_acorr[i] = abs(cross) / np.sqrt(v1 * v2) if v1 * v2 > 0 else 0.0
        if i >= kn and opt_m is None and np.all(abs_acorr[i - kn:i] < critical):
            opt_m = i - kn
    m = min(2 * max(opt_m, 1) if opt_m is not None else m_max, m_max)
    g = 0.0
    long_run = acv[0]
    for k in range(1, m + 1):
        weight = 1 if k / m <= .5 else 2 * (1 - k / m)
        g += 2 * weight * k * acv[k]
        long_run += 2 * weight * acv[k]
    if long_run == 0:
        return float(b_max)
    length = (2 * g ** 2 / (4 / 3 * long_run ** 2)) ** (1 / 3) * nobs ** (1 / 3)
    return float(min(length, b_max))


def dependent_weights(calendar_offsets, draws, windows):
    rng = np.random.default_rng(SEED)
    calendar_size = int(calendar_offsets.max()) + 1
    weights = {}
    for length in windows:
        shocks = rng.standard_normal((draws, calendar_size + length - 1))
        smoothed = sliding_window_view(shocks, length, axis=1).sum(axis=2) / np.sqrt(length)
        weights[length] = np.ascontiguousarray(smoothed[:, calendar_offsets] / len(calendar_offsets))
    return weights


def paired_ks(observed, scheduled, weights):
    thresholds = np.union1d(observed, scheduled)
    observed_cdf = (observed[:, None] <= thresholds).astype(float)
    scheduled_cdf = scheduled[:, None] <= thresholds
    contrasts = observed_cdf - scheduled_cdf
    empirical_difference = contrasts.mean(axis=0)
    location = int(np.argmax(np.abs(empirical_difference)))
    statistic = float(abs(empirical_difference[location]))

    centered = contrasts - empirical_difference
    pvalues = {}
    for length, multipliers in weights.items():
        exceedances = 0
        for start in range(0, len(multipliers), 2048):
            batch = multipliers[start:start + 2048] @ centered
            supremum = np.abs(batch).max(axis=1)
            exceedances += np.count_nonzero(supremum >= statistic - 1e-12)
        pvalues[f'paired_p_{length}m'] = (exceedances + 1) / (len(multipliers) + 1)

    return {'ks_d': statistic, 'threshold_share_pct': 100 * thresholds[location],
            'recorded_months_at_or_below': int(observed_cdf[:, location].sum()),
            'scheduled_months_at_or_below': int(scheduled_cdf[:, location].sum()), **pvalues}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    records = pd.read_csv(INPUT / 'per_tract_monthly_shares.csv', dtype={GEOID: str})
    legacy = pd.read_csv(INPUT / 'per_tract_kl_ks_results.csv', dtype={GEOID: str}).set_index(GEOID)
    shares = ['observed_share', 'scheduled_share']
    if records.duplicated([GEOID, 'year_month']).any() or not np.isfinite(records[shares]).all().all():
        raise ValueError('Expected one finite, paired share per tract and month')
    months = pd.PeriodIndex(sorted(records['year_month'].unique()), freq='M')
    month_ids = months.year * 12 + months.month
    ordered = records.sort_values('year_month')
    block_lengths = ordered.groupby(GEOID, sort=True).apply(
        lambda group: politis_white_block_length(group['observed_share'] - group['scheduled_share']),
        include_groups=False,
    )
    primary = int(round(block_lengths.median()))
    windows = []
    for length in [4, 2, 6, primary, 12]:
        if length not in windows:
            windows.append(length)
    weights = dependent_weights(np.asarray(month_ids - month_ids.min()), DRAWS, windows)

    rows = []
    for tract, group in records.sort_values('year_month').groupby(GEOID, sort=True):
        if not np.array_equal(group['year_month'], months.astype(str)):
            raise ValueError(f'Unexpected or missing months in tract {tract}')
        observed, scheduled = group[shares].to_numpy().T
        test = paired_ks(observed, scheduled, weights)
        reference = legacy.loc[tract]
        np.testing.assert_allclose(test['ks_d'], reference['ks_statistic'])
        rows.append({GEOID: tract, 'months': len(months), **test,
                     'politis_white_block_length': block_lengths[tract],
                     'mean_share_gap_pp': 100 * (observed - scheduled).mean(),
                     'original_ks_p': reference['ks_p_value'], 'original_ks_bh_q': reference['ks_p_value_bh']})
    results = pd.DataFrame(rows)
    if set(results[GEOID]) != set(legacy.index):
        raise ValueError('Paired and original results must cover the same tracts')
    for length in windows:
        p = results[f'paired_p_{length}m']
        results[f'paired_holm_{length}m'] = multipletests(p, method='holm')[1]
        results[f'paired_bh_{length}m'] = multipletests(p, method='fdr_bh')[1]
    results = results.sort_values([f'paired_p_{primary}m', 'ks_d', GEOID], ascending=[True, False, True])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)
    print(f'Tested {len(results)} tracts over {len(months)} paired months. Saved results to {args.output}')
    print(f'Median Politis-White block length: {block_lengths.median():.1f} months; '
          f'primary window: {primary} months')
    for length in windows:
        bh = results[f'paired_bh_{length}m'].lt(.05).sum()
        holm = results[f'paired_holm_{length}m'].lt(.05).sum()
        unadjusted = results[f'paired_p_{length}m'].lt(.05).sum()
        print(f'{length}-month window: {unadjusted} unadjusted p < 0.05, '
              f'{bh} BH q < 0.05, {holm} Holm p < 0.05')


if __name__ == '__main__':
    main()
