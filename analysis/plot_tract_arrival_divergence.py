import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

from data_cleaning.build_dataset import CLEANED_DIR, ROOT
from data_cleaning.prepare_analysis import build_arrival_tables, maximum_cdf_gap, monthly_share_cdfs


GEOID = 'tract_geoid'
GAP = 'mean_share_gap_pp'
INK = '#172733'
MUTED = '#455866'
GRID = '#dce5ea'
BLUE = '#3c78a6'
RUST = '#b95029'
ROWS_PER_PAGE = 60


def tract_name(geoid):
    return f'{int(geoid[-6:]) / 100:.2f}'


def header(figure, x, title, detail):
    figure.text(x, .945, title, fontsize=17, weight='bold', color=INK)
    figure.text(x, .898, detail, fontsize=9, color=MUTED)


def style_axis(ax, grid_axis):
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=GRID, linewidth=.65)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['bottom', 'left']].set_color('#a1b1bd')
    ax.tick_params(length=3, width=.6)


def plot_cdf(cdf, result, month_count, output):
    gap = maximum_cdf_gap(cdf)
    np.testing.assert_allclose(gap['gap'], result['ks_statistic'])
    spread = float(cdf['share_pct'].max() - cdf['share_pct'].min())
    pad = max(spread * .04, .0001)
    x = [cdf['share_pct'].iloc[0] - pad, *cdf['share_pct'], cdf['share_pct'].iloc[-1] + pad]

    figure, ax = plt.subplots(figsize=(9.1, 5.7))
    figure.subplots_adjust(left=.112, right=.965, bottom=.17, top=.795)
    title = f'Monthly arrival shares in tract {tract_name(result[GEOID])}'
    ks = result['ks_statistic']
    kl = result['mean_monthly_kl']
    details = f'{month_count} months   ·   KS D = {ks:.2f}   ·   Mean KL = {kl:.3g} nats'
    header(figure, .112, title, details)
    for column, color, label in [('observed', BLUE, 'Observed arrivals (511)'),
                                  ('scheduled', RUST, 'Scheduled arrivals (SFMTA)')]:
        ax.step(x, [0, *cdf[column], 1], where='post', color=color, lw=1.9, label=label)
    largest_gap = gap['gap']
    ax.vlines(gap['share_pct'], min(gap['observed'], gap['scheduled']),
              max(gap['observed'], gap['scheduled']), color=INK, lw=2.6,
              label=f'Largest vertical gap (D = {largest_gap:.2f})')
    ax.set(xlim=(x[0], x[-1]), ylim=(-.025, 1.045),
           xlabel='Tract share of citywide arrivals in a month (%)',
           ylabel='Fraction of months at or below this share')
    ax.legend(loc='upper left', frameon=False, fontsize=9)
    style_axis(ax, 'both')
    gap_points = 100 * gap['gap']
    figure.text(.112, .062, 'Each curve shows how often the monthly share was at or below each cutoff.', fontsize=8.5, color=MUTED)
    figure.text(.112, .038, f'The black line marks the widest gap ({gap_points:.0f} percentage points). KL summarizes the monthly mismatches.',
                fontsize=8.5, color=MUTED)
    figure.savefig(output / 'tract-ks-kl-cdf.png', dpi=195, facecolor='white')
    plt.close(figure)


def plot_gap_bars(data, detail, xlim, page=False):
    figure, ax = plt.subplots(figsize=(8.5, 11) if page else (9.0, 8.1))
    figure.subplots_adjust(left=.153, right=.959, top=.855, bottom=.136)
    header(figure, .153, 'Average difference in census tract arrival share', detail)
    labels = data[GEOID].map(tract_name)
    ax.barh(labels, data[GAP], height=.78, color=BLUE)
    ax.invert_yaxis()
    ax.margins(y=.012)
    ax.axvline(0, color=INK, lw=.9)
    ax.set(xlim=xlim, xlabel='Mean observed minus scheduled share (percentage points)', ylabel='Census tract')
    ax.tick_params(axis='y', labelsize=7.15 if page else 9, length=0)
    ax.xaxis.set_major_locator(MaxNLocator(7))
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    style_axis(ax, 'x')
    figure.text(.153, .052, 'Each bar shows the average difference between the recorded and scheduled shares.', fontsize=8.5, color=MUTED)
    figure.text(.153, .032, 'Right of zero means a higher recorded share. Left of zero means a lower recorded share.',
                fontsize=8.5, color=MUTED)
    return figure


def export_gaps(results, month_count, output):
    ranked = results.sort_values([GAP, GEOID], ascending=[False, True])
    extremes = pd.concat([ranked.head(12), ranked.tail(12)]).drop_duplicates(GEOID)
    extent = ranked[GAP].abs().max() * 1.065
    xlim = (-extent, extent)

    compact = plot_gap_bars(extremes, f'Largest gaps in each direction among {len(ranked)} tracts   ·   {month_count} months', xlim)
    compact.savefig(output / 'tract-arrival-share-gaps.png', dpi=195, facecolor='white')
    plt.close(compact)

    with PdfPages(output / 'all-tract-arrival-share-gaps.pdf') as pdf:
        for start in range(0, len(ranked), ROWS_PER_PAGE):
            page = ranked.iloc[start:start + ROWS_PER_PAGE]
            detail = f'Tracts ranked by signed gap · {start + 1}–{start + len(page)} of {len(ranked)} · {month_count} months'
            figure = plot_gap_bars(page, detail, xlim, page=True)
            pdf.savefig(figure, facecolor='white')
            plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs/visualizations/tract_ks_kl')
    parser.add_argument('--paired-results', type=Path, help='Defaults to tract-ks-paired-inference.csv in the output directory.')
    parser.add_argument('--results-output', type=Path, help='Defaults to tract-ks-kl-results.csv in the output directory.')
    args = parser.parse_args(argv)
    output = args.output_dir
    paired_path = args.paired_results or output / 'tract-ks-paired-inference.csv'
    results_path = args.results_output or output / 'tract-ks-kl-results.csv'
    paired = pd.read_csv(paired_path, dtype={GEOID: str})
    paired_p_columns = sorted(paired.filter(regex=r'^paired_p_\d+m$').columns)
    if not paired_p_columns:
        raise ValueError('Expected paired KS p-values in the results file')
    panel = pd.read_csv(CLEANED_DIR / 'sf_tract_month_transit.csv', dtype={GEOID: str})
    if panel.duplicated(['year_month', GEOID]).any():
        raise ValueError('Expected one row per census tract per month')
    tables, metadata = build_arrival_tables(panel)
    monthly = tables['per_tract_monthly_shares.csv']
    np.testing.assert_allclose(monthly.groupby('year_month')[['observed_share', 'scheduled_share']].sum(), 1)
    results = tables['per_tract_kl_ks_results.csv'].merge(
        paired[[GEOID, 'months', 'ks_d', *paired_p_columns]],
        on=[GEOID, 'months'], how='outer', validate='one_to_one',
    )
    if results[['ks_statistic', *paired_p_columns]].isna().any().any():
        raise ValueError('The paired KS results do not cover the same tract-month panel')
    np.testing.assert_allclose(results.pop('ks_d'), results['ks_statistic'])
    selected = results.sort_values(['ks_statistic', GEOID], ascending=[False, True]).iloc[0]
    cdf = monthly_share_cdfs(monthly.loc[monthly[GEOID].eq(selected[GEOID])])

    output.mkdir(parents=True, exist_ok=True)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(results_path, index=False)
    style = {'font.family': 'DejaVu Sans', 'font.size': 9.3, 'text.color': INK,
             'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED}
    with plt.rc_context(style):
        plot_cdf(cdf, selected, metadata['month_count'], output)
        export_gaps(results, metadata['month_count'], output)
    month_count = metadata['month_count']
    print(f'{len(results)} tracts across {month_count} months. '
          f'Saved figures to {output.resolve()} and results to {results_path.resolve()}')


if __name__ == '__main__':
    main()
