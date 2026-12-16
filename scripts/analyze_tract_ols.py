import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shapely
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant
from scipy.stats import spearmanr
from statsmodels.stats.diagnostic import linear_reset


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/cleaned'
NOTEBOOK = DATA / 'notebook'
GEOID = 'tract_geoid'
COVERAGE = 'quarter_mile_10_minute_service_population_coverage_pct_2026'
ANY_STOP_COVERAGE = 'quarter_mile_stop_population_coverage_pct_2026'
DENSITY = 'mean_stops_per_sqmi'
PER_CAPITA = 'mean_stops_per_1000_residents'
INCOME = 'median_household_income'
POVERTY = 'poverty_rate'
FREQUENCY = 'observed_arrivals_per_stop_per_day'
PUNCTUALITY = 'on_time_pct'
OUTCOMES = (FREQUENCY, PUNCTUALITY)
ACCESS = (COVERAGE, DENSITY, PER_CAPITA)
SCALES = {COVERAGE: 10, DENSITY: 10, PER_CAPITA: 1, INCOME: 10_000, POVERTY: 5}


def geographic_folds(points, indices, fold_count):
    if fold_count == 1:
        return [indices]
    axis = np.ptp(points[indices], axis=0).argmax()
    ordered = indices[np.argsort(points[indices, axis], kind='stable')]
    left_count = fold_count // 2
    split = len(ordered) * left_count // fold_count
    return (geographic_folds(points, ordered[:split], left_count)
            + geographic_folds(points, ordered[split:], fold_count - left_count))


def load_inputs():
    tracts = pd.read_csv(NOTEBOOK / 'tract_service_summary.csv', dtype={GEOID: str}).set_index(GEOID)
    panel = pd.read_csv(DATA / 'sf_tract_month_transit.csv', dtype={GEOID: str})
    if not tracts.index.is_unique or panel.duplicated([GEOID, 'year_month']).any():
        raise ValueError('Expected unique tract and tract-month rows')
    if not panel['data_quality_pass'].isin([True, False]).all():
        raise ValueError('Expected Boolean quality flags')
    geometry_table = pq.read_table(NOTEBOOK / 'service_tract_map.parquet', columns=[GEOID, 'geometry'])
    polygons = pd.Series(shapely.from_wkb(geometry_table['geometry'].to_pylist()),
                         index=geometry_table[GEOID].to_pylist()).loc[tracts.index]
    points = shapely.get_coordinates(shapely.point_on_surface(polygons.to_numpy()))
    if np.abs(points[:, 1]).max() <= 90:
        points[:, 0] *= np.cos(np.radians(points[:, 1].mean()))
    blocks = np.empty(len(points), dtype=int)
    for number, block in enumerate(geographic_folds(points, np.arange(len(points)), fold_count=5)):
        blocks[block] = number + 1
    tracts['spatial_fold'] = blocks
    tracts['log2_population_density'] = np.log2(tracts['population'].where(tracts['population'].gt(0)) / tracts['area_sqmi'])
    return tracts, panel, polygons


def fit(y, x):
    model = OLS(y, add_constant(x, has_constant='add'), missing='raise').fit(cov_type='HC3', use_t=True)
    if model.model.rank != model.model.exog.shape[1]:
        raise ValueError(f'Rank-deficient design for {y.name}: {list(x.columns)}')
    return model


def scaled_design(sample, access):
    columns = [access, INCOME, POVERTY]
    x = sample[columns]
    return (x - x.mean()).div(pd.Series(SCALES).loc[columns])


def rmse(errors):
    return np.sqrt(np.mean(np.asarray(errors) ** 2))


def validation_scores(model, groups):
    y = model.model.endog
    x = model.model.exog
    loo = model.get_influence().resid_press
    loo_mean = y - (y.sum() - y) / (len(y) - 1)
    block_error = np.empty(len(y))
    block_mean_error = np.empty(len(y))
    blocks = np.unique(groups)
    if len(blocks) != 5:
        raise ValueError('Expected five populated geographic validation folds')
    for block in blocks:
        test = groups == block
        coefficients, _, rank, _ = np.linalg.lstsq(x[~test], y[~test], rcond=None)
        if rank != x.shape[1]:
            raise ValueError('Rank-deficient spatial training fold')
        block_error[test] = y[test] - x[test] @ coefficients
        block_mean_error[test] = y[test] - y[~test].mean()
    return {
        'n': int(model.nobs), 'r_squared': model.rsquared, 'adjusted_r_squared': model.rsquared_adj,
        'rmse': rmse(model.resid), 'loo_rmse': rmse(loo), 'loo_mean_rmse': rmse(loo_mean),
        'spatial_rmse': rmse(block_error), 'spatial_mean_rmse': rmse(block_mean_error),
        'spatial_r_squared_vs_training_mean': 1 - (rmse(block_error) / rmse(block_mean_error)) ** 2,
    }


def interval(model, term):
    low, high = model.conf_int().loc[term]
    return {'estimate': model.params[term], 'ci_95_low': low, 'ci_95_high': high, 'p_value': model.pvalues[term]}


def feature_impacts(y, x, model):
    rows = []
    for term in x:
        reduced = fit(y, x.drop(columns=term))
        rows.append({
            'term': term, **interval(model, term),
            'pearson_r': x[term].corr(y), 'spearman_rho': spearmanr(x[term], y).statistic,
            'standardized_beta': model.params[term] * x[term].std() / y.std(),
            'drop_in_r_squared': model.rsquared - reduced.rsquared,
        })
    return rows


def audit_models(tracts, panel):
    published = pd.read_csv(NOTEBOOK / 'service_model_summary.csv').set_index(['outcome', 'access_measure'])
    published_coef = pd.read_csv(NOTEBOOK / 'service_model_coefficients.csv').set_index(
        ['outcome', 'access_measure', 'term'],
    ).sort_index()
    official = panel.drop_duplicates(GEOID).set_index(GEOID)['official_median_household_income']
    fits, features, diagnostics, sensitivities = [], [], [], []
    plot_inputs = {}
    for outcome in OUTCOMES:
        for access in ACCESS:
            keys = {'outcome': outcome, 'access': access}
            sample = tracts.dropna(subset=[outcome, access, INCOME, POVERTY])
            y = sample[outcome]
            x = scaled_design(sample, access)
            model = fit(y, x)
            reference = published.loc[(outcome, access)]
            np.testing.assert_allclose([model.nobs, model.rsquared, model.rsquared_adj, rmse(model.resid)],
                                       reference[['n', 'r_squared', 'adjusted_r_squared', 'rmse']].to_numpy(float))
            reference_terms = ['Intercept', 'access_scaled', 'income_per_10k', 'poverty_per_5pp']
            reference_coef = published_coef.loc[(outcome, access)].loc[reference_terms]
            np.testing.assert_allclose(model.params, reference_coef['estimate'])
            np.testing.assert_allclose(model.bse, reference_coef['std_error'])
            groups = sample['spatial_fold'].to_numpy()
            for spec, terms in [('adjusted', list(x)), ('access_only', [access]), ('income_poverty', [INCOME, POVERTY])]:
                candidate = model if spec == 'adjusted' else fit(y, x[terms])
                fits.append({**keys, 'model': spec, **validation_scores(candidate, groups)})
            features.extend({**keys, **row} for row in feature_impacts(y, x, model))
            influence = model.get_influence()
            cook = pd.Series(influence.cooks_distance[0], index=y.index)
            top = cook.idxmax()
            subset = y.index.drop(top)
            diagnostics.append({
                **keys, 'reset_hc3_p': float(linear_reset(model, power=3, cov_type='HC3').pvalue),
                'income_poverty_r': x[INCOME].corr(x[POVERTY]), 'max_cook_geoid': top,
                'max_cook_distance': cook[top], 'max_cook_leverage': influence.hat_matrix_diag[y.index.get_loc(top)],
                'access_slope_without_max_cook': fit(y.loc[subset], x.loc[subset]).params[access],
            })
            with_official = y.index[official.loc[y.index].notna()]
            with_population = y.index[sample['log2_population_density'].notna()]
            quadratic = x.assign(access_squared=x[access] ** 2)
            population_x = x.loc[with_population].assign(log2_population_density=sample['log2_population_density'])
            designs = [
                ('official_income_only', y.loc[with_official], x.loc[with_official], access),
                ('add_population_density', y.loc[with_population], population_x, access),
                ('quadratic_access', y, quadratic, 'access_squared'),
            ]
            if access == COVERAGE:
                any_stop = (sample[ANY_STOP_COVERAGE] - sample[ANY_STOP_COVERAGE].mean()) / 10
                designs.extend([
                    ('any_stop_instead', y, x.drop(columns=access).assign(**{ANY_STOP_COVERAGE: any_stop}), ANY_STOP_COVERAGE),
                    ('add_any_stop_coverage', y, x.assign(**{ANY_STOP_COVERAGE: any_stop}), access),
                ])
            for label, dependent, design, term in designs:
                candidate = fit(dependent, design)
                sensitivities.append({**keys, 'model': label, 'term': term, **interval(candidate, term),
                                      **validation_scores(candidate, tracts.loc[dependent.index, 'spatial_fold'].to_numpy())})
            if access in (COVERAGE, DENSITY):
                plot_inputs[outcome, access] = (sample, model)

    schedule_outcome = 'observed_arrivals_pct_of_scheduled'
    sample = tracts.loc[tracts['scheduled_arrivals'].gt(0)].dropna(
        subset=[schedule_outcome, COVERAGE, INCOME, POVERTY],
    )
    model = fit(sample[schedule_outcome], scaled_design(sample, COVERAGE))
    scores = validation_scores(model, sample['spatial_fold'].to_numpy())
    for term in (COVERAGE, INCOME, POVERTY):
        sensitivities.append({
            'outcome': schedule_outcome, 'access': COVERAGE, 'model': 'schedule_normalized',
            'term': term, **interval(model, term), **scores,
        })
    return fits, features, diagnostics, sensitivities, plot_inputs


def period_checks(tracts, panel):
    quality = panel.loc[panel['data_quality_pass']].copy()
    quality['stop_days'] = quality['observed_stop_count'] * quality['observed_service_days']
    quality['scheduled_stop_days'] = quality['bus_stop_count'] * quality['observed_service_days']
    months = sorted(quality['year_month'].unique())
    period = quality['year_month'].isin(months[:len(months) // 2])
    checks = []
    for name, frame in [('earlier', quality.loc[period]), ('later', quality.loc[~period]), ('full', quality)]:
        by_tract = frame.groupby(GEOID).agg(
            arrivals=('observed_arrivals', 'sum'), stop_days=('stop_days', 'sum'),
            scheduled_stop_days=('scheduled_stop_days', 'sum'), on_time=('on_time_arrivals', 'sum'),
            eligible=('on_time_eligible_arrivals', 'sum'), mean_stops_per_sqmi=('stops_per_sqmi', 'mean'),
        )
        by_tract[FREQUENCY] = by_tract['arrivals'] / by_tract['stop_days'].where(by_tract['stop_days'].gt(0))
        by_tract[PUNCTUALITY] = 100 * by_tract['on_time'] / by_tract['eligible'].where(by_tract['eligible'].gt(0))
        scheduled = 'arrivals_per_scheduled_stop_per_day'
        by_tract[scheduled] = by_tract['arrivals'] / by_tract['scheduled_stop_days'].where(by_tract['scheduled_stop_days'].gt(0))
        by_tract = by_tract.join(tracts[[COVERAGE, INCOME, POVERTY]])
        for outcome in [*OUTCOMES, scheduled]:
            for access in (COVERAGE, DENSITY):
                sample = by_tract.dropna(subset=[outcome, access, INCOME, POVERTY, FREQUENCY])
                model = fit(sample[outcome], scaled_design(sample, access))
                checks.append({'period': name, 'first_month': frame.year_month.min(), 'last_month': frame.year_month.max(),
                               'months': frame.year_month.nunique(), 'outcome': outcome, 'access': access,
                               **interval(model, access), 'n': int(model.nobs), 'r_squared': model.rsquared})
    return checks


def monthly_density_checks(panel):
    data = panel.loc[panel['data_quality_pass'] & panel['observed_stop_count'].gt(0)
                     & panel['on_time_eligible_arrivals'].gt(0)].dropna(subset=['stops_per_sqmi']).copy()
    data['density_per_10'] = data['stops_per_sqmi'] / 10
    data['arrivals_per_day'] = data['observed_arrivals'] / data['observed_service_days']
    data[FREQUENCY] = data['arrivals_per_day'] / data['observed_stop_count']
    data[PUNCTUALITY] = 100 * data['on_time_arrivals'] / data['on_time_eligible_arrivals']
    data['log_arrivals_per_day'] = np.log(data['arrivals_per_day'])
    data['log_observed_stops'] = np.log(data['observed_stop_count'])
    data['log_arrivals_per_stop_day'] = np.log(data[FREQUENCY])
    effects = pd.get_dummies(data[[GEOID, 'year_month']], drop_first=True, dtype=float)
    effects.insert(0, 'const', 1.0)
    design = effects.assign(density_per_10=data['density_per_10'])
    outcomes = [*OUTCOMES, 'log_arrivals_per_day', 'log_observed_stops', 'log_arrivals_per_stop_day']
    block = data[['density_per_10', *outcomes]].to_numpy()
    basis, _ = np.linalg.qr(effects.to_numpy())
    residual = block - basis @ (basis.T @ block)
    density = residual[:, 0]
    ss_density = density @ density
    share = ss_density / ((block[:, 0] - block[:, 0].mean()) ** 2).sum()
    biggest = pd.Series(density ** 2, index=data[GEOID]).groupby(level=0).sum().max() / ss_density
    rows = []
    for index, outcome in enumerate(outcomes, 1):
        model = OLS(data[outcome], design, missing='raise').fit(
            method='qr', cov_type='cluster', cov_kwds={'groups': data[GEOID]}, use_t=True,
        )
        target = residual[:, index]
        coefficient = model.params['density_per_10']
        np.testing.assert_allclose(coefficient, density @ target / ss_density, atol=1e-11)
        rows.append({'outcome': outcome, 'n': len(data), 'tracts': data[GEOID].nunique(),
                     'months': data['year_month'].nunique(), 'density_within_variation_share': share,
                     'largest_tract_variation_share': biggest,
                     'partial_r_squared': 1 - ((target - coefficient * density) ** 2).sum() / (target @ target),
                     **interval(model, 'density_per_10')})
    return rows


def access_equity(tracts):
    rows = []
    for access in ACCESS:
        data = tracts.dropna(subset=[access, INCOME, POVERTY])
        x = scaled_design(data, access)[[INCOME, POVERTY]]
        model = fit(data[access], x)
        rows.extend({'outcome': access, 'n': len(data), 'r_squared': model.rsquared, **row}
                    for row in feature_impacts(data[access], x, model))
    return rows


def draw_scatter(ax, x, y, intercept, slope):
    endpoints = np.array([x.min(), x.max()])
    ax.scatter(x, y, s=16, color='#167181', alpha=.48, linewidths=0, zorder=2)
    ax.plot(endpoints, intercept + slope * endpoints, color='#a44624', linewidth=2, zorder=3)
    ax.set_axisbelow(True)
    ax.grid(axis='y', linewidth=.6, color='#dbe3e8')
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(length=3, width=.6)


def socioeconomic_models(tracts, panel):
    official = panel.drop_duplicates(GEOID).set_index(GEOID)['official_median_household_income']
    fits, features, plots = [], [], {}
    for outcome in OUTCOMES:
        sample = tracts.dropna(subset=[outcome, INCOME, POVERTY])
        y = sample[outcome]
        x = scaled_design(sample, COVERAGE)[[INCOME, POVERTY]]
        coverage = (sample[COVERAGE] - sample[COVERAGE].mean()) / SCALES[COVERAGE]
        official_ids = sample.index[official.loc[sample.index].notna()]
        candidates = {
            'income_only': x[[INCOME]],
            'poverty_only': x[[POVERTY]],
            'income_and_poverty': x,
            'add_10_minute_population_coverage': x.assign(
                **{COVERAGE: coverage}
            ).dropna(),
            'add_population_density': x.assign(log2_population_density=sample['log2_population_density']).dropna(),
            'official_income_only': x.loc[official_ids],
            'quadratic_income_and_poverty': x.assign(income_squared=x[INCOME] ** 2, poverty_squared=x[POVERTY] ** 2),
        }
        for name, design in candidates.items():
            target = y.loc[design.index]
            model = fit(target, design)
            keys = {'outcome': outcome, 'model': name}
            row = {**keys, **validation_scores(model, sample.loc[design.index, 'spatial_fold'].to_numpy())}
            if name == 'income_and_poverty':
                row['joint_hc3_p'] = float(model.f_pvalue)
            fits.append(row)
            features.extend({**keys, **row} for row in feature_impacts(target, design, model))
        plots[outcome] = sample
    return fits, features, plots


def plot_socioeconomic_relationships(samples, output):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    fig.subplots_adjust(left=.10, bottom=.115, right=.965, top=.81, wspace=.31, hspace=.58)
    fig.text(.10, .94, 'Income, poverty, and bus service in San Francisco', fontsize=19, weight='bold')
    sample_sizes = ', '.join(str(size) for size in sorted({len(sample) for sample in samples.values()}))
    fig.text(.10, .887, f'{sample_sizes} census tracts · 2020–2024 ACS · 50 retained service months, Mar 2022–Sep 2026',
             fontsize=10, color='#455866')
    for row, term, xlabel, divisor in zip(
        axes, [INCOME, POVERTY], ['Median household income ($1,000s)', 'Residents below poverty (%)'], [1_000, 1],
    ):
        for ax, outcome, heading, ylabel in zip(
            row, OUTCOMES, ['Observed frequency', 'Schedule adherence'],
            ['Arrivals per observed stop per service day', 'On-time arrivals (%)'],
        ):
            sample = samples[outcome]
            x, y = sample[term] / divisor, sample[outcome]
            model = fit(y, x.to_frame())
            np.testing.assert_allclose(model.rsquared, x.corr(y) ** 2)
            draw_scatter(ax, x, y, model.params['const'], model.params[term])
            ax.set(xlabel=xlabel, ylabel=ylabel)
            ax.set_title(f'{heading}  ·  R² = {model.rsquared:.3f}', loc='left', pad=9)
    fig.text(.10, .035, 'Each dot represents one tract. Each line fits a single predictor by ordinary least squares.',
             color='#455866', fontsize=9)
    fig.savefig(output / 'tract-ols-socioeconomic-status.png', dpi=180, facecolor='white')
    plt.close(fig)


def plot_relationships(plot_inputs, output):
    for access, name, title, xlabel in [
        (COVERAGE, 'tract-ols.png', '10-minute-service access and service quality',
         'Estimated population within 1/4 mile of 10-minute service (%)'),
        (DENSITY, 'tract-ols-stop-density.png', 'Bus stop density and service quality',
         'Scheduled bus stops per square mile'),
    ]:
        figure, axes = plt.subplots(2, 2, figsize=(11, 7.5))
        figure.subplots_adjust(left=.10, bottom=.11, right=.965, top=.82, wspace=.31, hspace=.58)
        figure.text(.10, .94, title, fontsize=20, weight='bold')
        figure.text(.10, .89, 'San Francisco census tracts · One dot per tract · 50 retained months, Mar 2022–Sep 2026',
                    fontsize=10, color='#455866')
        for (raw_ax, adjusted_ax), outcome, heading, ylabel, adjusted_ylabel in zip(
            axes.T, OUTCOMES, ['Observed frequency', 'Schedule adherence'],
            ['Arrivals per observed stop per service day', 'On-time arrivals (%)'],
            ['Residual arrivals per stop per day', 'Residual on-time share (pp)'],
        ):
            sample, adjusted = plot_inputs[outcome, access]
            x = sample[access]
            y = sample[outcome]
            model = fit(y, x.to_frame())
            draw_scatter(raw_ax, x, y, model.params['const'], model.params[access])
            raw_ax.set(xlabel=xlabel, ylabel=ylabel)
            raw_ax.set_title(f'{heading}  ·  Raw OLS  ·  R² = {model.rsquared:.3f}  ·  n = {len(sample)}', loc='left', pad=9)

            controls = scaled_design(sample, access)[[INCOME, POVERTY]]
            x_residual = fit(x, controls).resid
            y_residual = fit(y, controls).resid
            slope = adjusted.params[access] / SCALES[access]
            np.testing.assert_allclose(slope, (x_residual @ y_residual) / (x_residual @ x_residual))
            if access == COVERAGE:
                adjusted_xlabel = 'Residual 10-minute-service population coverage (pp)'
            else:
                adjusted_xlabel = 'Residual scheduled stops per square mile'
            draw_scatter(adjusted_ax, x_residual, y_residual, 0, slope)
            adjusted_ax.set(xlabel=adjusted_xlabel, ylabel=adjusted_ylabel)
            adjusted_ax.set_title(f'{heading}  ·  Adjusted OLS  ·  Model R² = {adjusted.rsquared:.3f}', loc='left', pad=9)
        figure.text(.10, .035, 'Bottom panels remove the linear associations of income and poverty from both axes.',
                    color='#455866', fontsize=9)
        figure.savefig(output / name, dpi=180, facecolor='white')
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs/tract_ols')
    output = parser.parse_args().output_dir
    output.mkdir(parents=True, exist_ok=True)
    tracts, panel, _ = load_inputs()
    fits, features, diagnostics, sensitivities, plot_inputs = audit_models(tracts, panel)
    ses_fits, ses_features, ses_plots = socioeconomic_models(tracts, panel)
    tables = {
        'fit': fits, 'features': features, 'diagnostics': diagnostics, 'sensitivities': sensitivities,
        'periods': period_checks(tracts, panel), 'monthly_fixed_effects': monthly_density_checks(panel),
        'access_equity': access_equity(tracts), 'socioeconomic-fit': ses_fits, 'socioeconomic-features': ses_features,
    }
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(output / f'{name}.csv', index=False)
    tracts.to_csv(output / 'tract-inputs.csv')
    style = {'font.family': 'DejaVu Sans', 'font.size': 9, 'text.color': '#172733',
             'axes.labelcolor': '#172733', 'axes.edgecolor': '#aab7c0',
             'xtick.color': '#455866', 'ytick.color': '#455866'}
    with plt.rc_context(style):
        plot_socioeconomic_relationships(ses_plots, output)
        plot_relationships(plot_inputs, output)
    print(f'Validated six published fits. Wrote census tract OLS results to {output.resolve()}')


if __name__ == '__main__':
    main()
