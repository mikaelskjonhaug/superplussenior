import hashlib
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import ks_2samp, spearmanr
from statsmodels.stats.multitest import multipletests

try:
    from data_cleaning import build_dataset
except ImportError:
    import build_dataset

ROOT = build_dataset.ROOT
NOTEBOOK_DIR = build_dataset.NOTEBOOK_DIR
NOTEBOOK_MANIFEST = ROOT / 'data' / 'notebook_inputs.json'
ZIP_MONTH_FILE = build_dataset.ZIP_MONTH_FILE
STREET_FILE = build_dataset.STREET_FILE
MIN_OBSERVED_DAYS = build_dataset.MIN_OBSERVED_DAYS


def monthly_share_cdfs(area_months):
    observed = 100 * area_months['observed_share']
    scheduled = 100 * area_months['scheduled_share']
    share_values = pd.concat([observed, scheduled]).sort_values().unique()
    rows = []
    for share in share_values:
        rows.append({
            'share_pct': share,
            'observed': (observed <= share).mean(),
            'scheduled': (scheduled <= share).mean(),
        })
    cdf = pd.DataFrame(rows)
    cdf['gap'] = (cdf['observed'] - cdf['scheduled']).abs()
    return cdf


def maximum_cdf_gap(cdf):
    largest = cdf['gap'].max()
    tied = cdf[np.isclose(cdf['gap'], largest, rtol=0, atol=1e-12)]
    return tied.sort_values('share_pct').iloc[0]


def build_arrival_tables(monthly, area_column='tract_geoid', area_name='tract'):
    quality = (
        monthly['volume_quality_pass']
        & monthly['citywide_observed_service_days'].ge(MIN_OBSERVED_DAYS)
    )
    failed_months = monthly.loc[~quality, 'year_month'].unique().tolist()
    arrivals = monthly.loc[quality, [
        'year_month', area_column, 'observed_arrivals', 'scheduled_arrivals'
    ]].copy()
    retained_months = arrivals['year_month'].nunique()
    excluded_rows = int((~quality).sum())
    print(
        f'Quality-passing {area_name}-month arrival comparisons: '
        f'{len(arrivals):,} rows across {retained_months:,} months; '
        f'{len(failed_months):,} months excluded ({excluded_rows:,} rows)'
    )
    if area_name == 'tract' and failed_months:
        print(f'Excluded months: {", ".join(failed_months)}')

    active = arrivals.groupby(area_column)['scheduled_arrivals'].sum()
    area_count = arrivals[area_column].nunique()
    inactive_count = int((active <= 0).sum())
    rows_before_schedule_filter = len(arrivals)
    arrivals = arrivals[arrivals[area_column].isin(active[active > 0].index)].copy()
    print(
        f'{area_name.title()}s with scheduled service: '
        f'{area_count - inactive_count:,} of {area_count:,}; '
        f'{rows_before_schedule_filter - len(arrivals):,} rows excluded; '
        f'{len(arrivals):,} paired rows retained'
    )
    observed_total = arrivals.groupby('year_month')['observed_arrivals'].transform('sum')
    scheduled_total = arrivals.groupby('year_month')['scheduled_arrivals'].transform('sum')
    arrivals['observed_share'] = arrivals['observed_arrivals'] / observed_total
    arrivals['scheduled_share'] = arrivals['scheduled_arrivals'] / scheduled_total
    arrivals['share_gap_pp'] = 100 * (
        arrivals['observed_share'] - arrivals['scheduled_share']
    )

    result_rows = []
    for area_id, area_months in arrivals.groupby(area_column):
        observed = area_months['observed_share']
        scheduled = area_months['scheduled_share']

        observed_tract = observed.clip(1e-12, 1 - 1e-12)
        scheduled_tract = scheduled.clip(1e-12, 1 - 1e-12)
        observed_rest = 1 - observed_tract
        scheduled_rest = 1 - scheduled_tract
        tract_kl = observed_tract * np.log(observed_tract / scheduled_tract)
        rest_kl = observed_rest * np.log(observed_rest / scheduled_rest)
        monthly_kl = tract_kl + rest_kl

        ks_test = ks_2samp(observed, scheduled)
        gap = maximum_cdf_gap(monthly_share_cdfs(area_months))
        result_rows.append({
            area_column: area_id,
            'months': len(area_months),
            'mean_observed_share_pct': 100 * observed.mean(),
            'mean_scheduled_share_pct': 100 * scheduled.mean(),
            'mean_share_gap_pp': 100 * (observed - scheduled).mean(),
            'mean_absolute_relative_gap_pct': (
                100 * ((observed - scheduled).abs() / scheduled).mean()
            ),
            'mean_monthly_kl': monthly_kl.mean(),
            'ks_statistic': ks_test.statistic,
            'ks_gap_share_pct': gap['share_pct'],
            'ks_p_value': ks_test.pvalue,
        })

    results = pd.DataFrame(result_rows)
    results['direction'] = 'lower observed share'
    results.loc[results['mean_share_gap_pp'] > 0, 'direction'] = 'higher observed share'
    results['ks_p_05'] = results['ks_p_value'] < 0.05
    rejected, adjusted, _, _ = multipletests(results['ks_p_value'], method='fdr_bh')
    results['ks_p_value_bh'] = adjusted
    results['ks_bh_05'] = rejected
    results = results.sort_values('mean_monthly_kl', ascending=False).reset_index(drop=True)

    selected = results.sort_values(
        ['ks_p_value_bh', 'ks_p_value', 'mean_monthly_kl'],
        ascending=[True, True, False],
    ).iloc[0]
    metadata = {
        'month_count': int(arrivals['year_month'].nunique()),
        f'{area_name}_count': int(arrivals[area_column].nunique()),
        'quality_flagged_months': failed_months,
        f'most_significant_{area_name}': selected[area_column],
    }
    tables = {
        f'per_{area_name}_monthly_shares.csv': arrivals,
        f'per_{area_name}_kl_ks_results.csv': results,
    }

    if area_name == 'tract':
        selected_months = arrivals[
            arrivals[area_column] == selected[area_column]
        ]
        selected_cdf = monthly_share_cdfs(selected_months)
        selected_cdf.insert(0, area_column, selected[area_column])
        tables['selected_tract_monthly_cdf.csv'] = selected_cdf
        metadata['flagged_tract_geoids'] = results.loc[
            results['ks_bh_05'], area_column
        ].tolist()
    else:
        metadata['flagged_zip_codes'] = results.loc[
            results['ks_bh_05'], area_column
        ].tolist()
    return tables, metadata


def build_service_tables(monthly, tract_areas):
    quality = monthly[monthly['data_quality_pass']].copy()
    print(f'Service data after keeping quality-passing tract-months: {len(quality):,} rows')
    quality['stop_days'] = quality['observed_stop_count'] * quality['observed_service_days']
    quality['weighted_delay'] = (
        quality['mean_delay_minutes'] * quality['on_time_eligible_arrivals']
    )
    by_tract = quality.groupby('tract_geoid', as_index=False).agg(
        months_quality_pass=('year_month', 'nunique'),
        mean_bus_stop_count=('bus_stop_count', 'mean'),
        mean_stops_per_sqmi=('stops_per_sqmi', 'mean'),
        mean_stops_per_1000_residents=('stops_per_1000_residents', 'mean'),
        scheduled_arrivals=('scheduled_arrivals', 'sum'),
        observed_arrivals=('observed_arrivals', 'sum'),
        stop_days=('stop_days', 'sum'),
        on_time_arrivals=('on_time_arrivals', 'sum'),
        eligible_arrivals=('on_time_eligible_arrivals', 'sum'),
        weighted_delay=('weighted_delay', 'sum'),
    )
    context_columns = [
        'tract_geoid', 'area_sqmi', 'quarter_mile_stop_coverage_pct_2026',
        'quarter_mile_10_minute_service_coverage_pct_2026',
        'quarter_mile_15_minute_service_coverage_pct_2026',
        'quarter_mile_stop_population_coverage_pct_2026',
        'quarter_mile_10_minute_service_population_coverage_pct_2026',
        'quarter_mile_15_minute_service_population_coverage_pct_2026',
        'acs_year', 'population',
        'median_household_income', 'median_household_income_source',
        'poverty_universe', 'below_poverty',
        'poverty_rate',
    ]
    context = monthly[context_columns].drop_duplicates('tract_geoid')
    by_tract = context.merge(by_tract, on='tract_geoid', how='left')
    by_tract = build_dataset.add_tract_flags(by_tract)
    by_tract['observed_arrivals_per_stop_per_day'] = (
        by_tract['observed_arrivals'] / by_tract['stop_days']
    )
    by_tract['observed_arrivals_pct_of_scheduled'] = (
        100 * by_tract['observed_arrivals'] / by_tract['scheduled_arrivals']
    )
    by_tract['on_time_pct'] = (
        100 * by_tract['on_time_arrivals'] / by_tract['eligible_arrivals']
    )
    by_tract['mean_delay_minutes'] = (
        by_tract['weighted_delay'] / by_tract['eligible_arrivals']
    )
    by_tract = by_tract.drop(columns=['stop_days', 'weighted_delay'])

    pairs = [
        ('median_household_income', 'observed_arrivals_per_stop_per_day'),
        ('median_household_income', 'on_time_pct'),
        ('poverty_rate', 'observed_arrivals_per_stop_per_day'),
        ('poverty_rate', 'on_time_pct'),
        ('mean_stops_per_sqmi', 'observed_arrivals_per_stop_per_day'),
        ('mean_stops_per_1000_residents', 'observed_arrivals_per_stop_per_day'),
        ('quarter_mile_stop_coverage_pct_2026', 'observed_arrivals_per_stop_per_day'),
        (
            'quarter_mile_10_minute_service_coverage_pct_2026',
            'observed_arrivals_per_stop_per_day',
        ),
        (
            'quarter_mile_10_minute_service_population_coverage_pct_2026',
            'observed_arrivals_per_stop_per_day',
        ),
        (
            'quarter_mile_15_minute_service_coverage_pct_2026',
            'observed_arrivals_per_stop_per_day',
        ),
        (
            'quarter_mile_15_minute_service_population_coverage_pct_2026',
            'observed_arrivals_per_stop_per_day',
        ),
    ]
    correlation_rows = []
    for first, second in pairs:
        complete = by_tract[[first, second]].dropna().astype(float)
        rho, p_value = spearmanr(complete[first], complete[second])
        correlation_rows.append({
            'first_variable': first,
            'second_variable': second,
            'spearman_rho': rho,
            'p_value': p_value,
            'tract_count': len(complete),
        })

    outcomes = {
        'observed_arrivals_per_stop_per_day': 'Arrivals per stop per service day',
        'on_time_pct': 'Arrivals within the schedule-adherence window (%)',
    }
    access_labels = {
        'quarter_mile_10_minute_service_population_coverage_pct_2026': (
            'Population near 10-minute service (+10 points)'
        ),
        'quarter_mile_10_minute_service_coverage_pct_2026': (
            'Tract area near 10-minute service (+10 points)'
        ),
        'quarter_mile_15_minute_service_population_coverage_pct_2026': (
            'Population near 15-minute service (+10 points)'
        ),
        'quarter_mile_15_minute_service_coverage_pct_2026': (
            'Tract area near 15-minute service (+10 points)'
        ),
        'mean_stops_per_sqmi': 'Stops per square mile (+10)',
        'mean_stops_per_1000_residents': 'Stops per 1,000 residents (+1)',
    }
    coefficient_rows = []
    model_rows = []
    model_specs = []
    for access, label in access_labels.items():
        if access == 'mean_stops_per_1000_residents':
            model_specs.append((access, label, 'all_positive_population'))
        else:
            model_specs.append((access, label, 'all_eligible'))
    model_specs.append(('mean_stops_per_1000_residents',
                        access_labels['mean_stops_per_1000_residents'],
                        'excluding_special_use'))
    for outcome, outcome_label in outcomes.items():
        for access, access_label, sample in model_specs:
            columns = [outcome, access, 'median_household_income', 'poverty_rate']
            data = by_tract.dropna(subset=columns).copy()
            if sample == 'excluding_special_use':
                data = data.loc[~data['special_land_use'] & ~data['water_only']].copy()
            data[columns] = data[columns].astype(float)
            data['income_per_10k'] = (
                data['median_household_income']
                - data['median_household_income'].mean()
            ) / 10_000
            data['poverty_per_5pp'] = (
                data['poverty_rate'] - data['poverty_rate'].mean()
            ) / 5
            divisor = 1 if access == 'mean_stops_per_1000_residents' else 10
            data['access_scaled'] = (data[access] - data[access].mean()) / divisor
            model = smf.ols(
                f'{outcome} ~ access_scaled + income_per_10k + poverty_per_5pp',
                data=data,
            ).fit(cov_type='HC3', use_t=True)
            intervals = model.conf_int()
            model_rows.append({
                'sample': sample,
                'outcome': outcome,
                'outcome_label': outcome_label,
                'access_measure': access,
                'access_label': access_label,
                'n': int(model.nobs),
                'r_squared': model.rsquared,
                'adjusted_r_squared': model.rsquared_adj,
                'rmse': np.sqrt(np.mean(model.resid ** 2)),
                'standard_errors': 'HC3',
            })
            labels = {
                'Intercept': 'Intercept',
                'access_scaled': access_label,
                'income_per_10k': 'Median income (+$10,000)',
                'poverty_per_5pp': 'Poverty rate (+5 points)',
            }
            for term in model.params.index:
                coefficient_rows.append({
                    'sample': sample,
                    'outcome': outcome,
                    'outcome_label': outcome_label,
                    'access_measure': access,
                    'access_label': access_label,
                    'term': term,
                    'term_label': labels[term],
                    'estimate': model.params[term],
                    'std_error': model.bse[term],
                    'p_value': model.pvalues[term],
                    'ci_95_low': intervals.loc[term, 0],
                    'ci_95_high': intervals.loc[term, 1],
                    'n': int(model.nobs),
                    'standard_errors': 'HC3',
                })

    metadata = {
        'income_service_tract_count': int(
            by_tract[['median_household_income', 'on_time_pct']].dropna().shape[0]
        ),
        'ten_minute_coverage_full_tracts': int(
            by_tract['quarter_mile_10_minute_service_coverage_pct_2026'].ge(99.99).sum()
        ),
        'median_10_minute_coverage_pct': float(
            by_tract['quarter_mile_10_minute_service_coverage_pct_2026'].median()
        ),
        'fifteen_minute_coverage_full_tracts': int(
            by_tract['quarter_mile_15_minute_service_coverage_pct_2026'].ge(99.99).sum()
        ),
        'median_15_minute_coverage_pct': float(
            by_tract['quarter_mile_15_minute_service_coverage_pct_2026'].median()
        ),
        'ten_minute_population_coverage_full_tracts': int(
            by_tract[
                'quarter_mile_10_minute_service_population_coverage_pct_2026'
            ].ge(99.99).sum()
        ),
        'median_10_minute_population_coverage_pct': float(
            by_tract[
                'quarter_mile_10_minute_service_population_coverage_pct_2026'
            ].median()
        ),
        'fifteen_minute_population_coverage_full_tracts': int(
            by_tract[
                'quarter_mile_15_minute_service_population_coverage_pct_2026'
            ].ge(99.99).sum()
        ),
        'median_15_minute_population_coverage_pct': float(
            by_tract[
                'quarter_mile_15_minute_service_population_coverage_pct_2026'
            ].median()
        ),
    }
    coefficients = pd.DataFrame(coefficient_rows)
    models = pd.DataFrame(model_rows)
    tables = {
        'tract_service_summary.csv': by_tract,
        'service_correlations.csv': pd.DataFrame(correlation_rows),
        'service_model_coefficients.csv': coefficients.loc[
            coefficients['sample'].ne('excluding_special_use')
        ].drop(columns='sample'),
        'service_model_summary.csv': models.loc[
            models['sample'].ne('excluding_special_use')
        ].drop(columns='sample'),
        'population_sensitivity_coefficients.csv': coefficients.loc[
            coefficients['access_measure'].eq('mean_stops_per_1000_residents')
        ],
    }
    return tables, tract_areas.merge(by_tract, on='tract_geoid', how='left'), metadata


def build_cleaning_audit(monthly):
    rows = []
    for month, data in monthly.groupby('year_month', sort=True):
        observed = int(data['observed_arrivals'].sum())
        eligible = int(data['on_time_eligible_arrivals'].sum())
        rows.append({
            'year_month': month,
            'tract_month_rows': len(data),
            'retained_observations': observed,
            'schedule_eligible_observations': eligible,
            'missing_scheduled_time_retained': observed - eligible,
            'scheduled_arrivals': int(data['scheduled_arrivals'].sum()),
            'citywide_service_days': int(data['citywide_observed_service_days'].iloc[0]),
            'volume_pct_of_typical': data['volume_pct_of_typical'].iloc[0],
            'tract_rows_passing_quality': int(data['data_quality_pass'].sum()),
            'tract_rows_failing_quality': int((~data['data_quality_pass']).sum()),
            'month_volume_quality_pass': bool(data['volume_quality_pass'].iloc[0]),
            'month_analysis_quality_pass': bool(
                data['volume_quality_pass'].iloc[0]
                and data['citywide_observed_service_days'].iloc[0] >= MIN_OBSERVED_DAYS
            ),
        })
    audit = pd.DataFrame(rows)
    raw_columns = [
        'raw_stops', 'stops_within_bounds',
        'stops_outside_sf_bounds_removed',
        'invalid_stop_coordinates_removed', 'unmatched_stops_removed',
        'duplicate_tract_matches_removed', 'stops_matched_to_tract',
        'raw_observations', 'non_muni_bus_rows_removed',
        'invalid_relationship_rows_removed', 'duplicate_rows_removed',
        'unmatched_stop_rows_removed', 'invalid_service_date_rows_removed',
        'outside_month_rows_removed', 'missing_observed_time_rows_removed',
    ]
    detailed = []
    audit_dir = build_dataset.CLEANING_AUDIT_DIR
    if audit_dir.exists():
        for path in sorted(audit_dir.glob('cleaning_*.csv')):
            detailed.append(pd.read_csv(path))
    if detailed:
        raw_audit = pd.concat(detailed, ignore_index=True)
        available = [column for column in raw_columns if column in raw_audit]
        raw_audit = raw_audit[['year_month', *available]]
        audit = audit.merge(raw_audit, on='year_month', how='left', validate='one_to_one')
    for column in raw_columns:
        if column not in audit:
            audit[column] = pd.NA
    audit['audit_source'] = 'saved tract-month checkpoint'
    audit.loc[
        audit['raw_observations'].notna(), 'audit_source'
    ] = 'saved raw-cleaning audit'
    return audit


def file_content(path):
    content = path.read_bytes()
    if path.suffix in {'.csv', '.txt', '.json'}:
        content = content.replace(b'\r\n', b'\n')
    return content


def write_notebook_manifest(tables, geography):
    output_rows = {'analysis_metadata.json': None}
    output_rows.update({name: len(table) for name, table in tables.items()})
    output_rows.update({name: len(data) for name, data in geography.items()})
    files = []
    for filename in sorted(output_rows):
        path = NOTEBOOK_DIR / filename
        content = file_content(path)
        details = {
            'path': path.relative_to(ROOT).as_posix(),
            'bytes': len(content),
            'sha256': hashlib.sha256(content).hexdigest(),
        }
        if output_rows[filename] is not None:
            details['rows'] = output_rows[filename]
        files.append(details)
    builders = []
    for path in [ROOT / 'data_cleaning' / 'build_dataset.py', Path(__file__)]:
        content = file_content(path)
        builders.append({
            'path': path.relative_to(ROOT).as_posix(),
            'sha256': hashlib.sha256(content).hexdigest(),
        })
    manifest = {
        'notebook': 'notebooks/sf_income_and_arrival_analysis.ipynb',
        'builders': builders,
        'text_line_endings': 'LF for CSV and JSON',
        'files': files,
    }
    NOTEBOOK_MANIFEST.write_text(
        json.dumps(manifest, indent=2) + '\n', encoding='utf-8', newline='\n'
    )


def build_notebook_data(monthly, tract_areas, transit_stops, income_tables):
    NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)
    tract_tables, metadata = build_arrival_tables(monthly)
    zip_monthly = pd.read_csv(ZIP_MONTH_FILE, dtype={'zip_code': 'string'})
    zip_tables, zip_metadata = build_arrival_tables(
        zip_monthly, area_column='zip_code', area_name='zip'
    )
    service_tables, service_map, service_metadata = build_service_tables(
        monthly, tract_areas
    )
    map_results = tract_tables['per_tract_kl_ks_results.csv'][[
        'tract_geoid', 'mean_share_gap_pp', 'ks_bh_05'
    ]]
    arrival_map = service_map.merge(map_results, on='tract_geoid', how='left')
    arrival_map['difference'] = 'No corrected KS flag'
    confirmed = arrival_map['ks_bh_05'].fillna(False)
    arrival_map.loc[
        confirmed & arrival_map['mean_share_gap_pp'].lt(0), 'difference'
    ] = 'Flagged: smaller recorded share'
    arrival_map.loc[
        confirmed & arrival_map['mean_share_gap_pp'].gt(0), 'difference'
    ] = 'Flagged: larger recorded share'
    arrival_map.loc[
        arrival_map['mean_share_gap_pp'].isna(), 'difference'
    ] = 'No scheduled bus service'
    poverty_gap = arrival_map.loc[
        arrival_map['ks_bh_05'].fillna(False),
        ['poverty_rate', 'mean_share_gap_pp'],
    ].dropna()
    poverty_gap_rho, poverty_gap_p = spearmanr(
        poverty_gap['poverty_rate'], poverty_gap['mean_share_gap_pp']
    )
    street_edges = gpd.read_parquet(STREET_FILE).to_crs(tract_areas.crs)

    comparisons = []
    for geography, results in [
        ('Census tracts', tract_tables['per_tract_kl_ks_results.csv']),
        ('ZIP codes', zip_tables['per_zip_kl_ks_results.csv']),
    ]:
        raw_count = int(results['ks_p_05'].sum())
        adjusted_count = int(results['ks_bh_05'].sum())
        comparisons.append({
            'geography': geography,
            'area_count': len(results),
            'month_count': int(results['months'].max()),
            'median_monthly_kl': results['mean_monthly_kl'].median(),
            'mean_monthly_kl': results['mean_monthly_kl'].mean(),
            'maximum_monthly_kl': results['mean_monthly_kl'].max(),
            'median_mean_absolute_relative_gap_pct': (
                results['mean_absolute_relative_gap_pct'].median()
            ),
            'ks_unadjusted_p_below_05_count': raw_count,
            'ks_unadjusted_p_below_05_pct': 100 * raw_count / len(results),
            'ks_bh_q_below_05_count': adjusted_count,
            'ks_bh_q_below_05_pct': 100 * adjusted_count / len(results),
        })

    tables = {}
    tables.update(income_tables)
    tables.update(tract_tables)
    tables.update(zip_tables)
    tables.update(service_tables)
    tables['cleaning_audit.csv'] = build_cleaning_audit(monthly)
    tables['geography_kl_ks_summary.csv'] = pd.DataFrame(comparisons)
    for filename, table in tables.items():
        table.to_csv(NOTEBOOK_DIR / filename, index=False)

    geography = {
        'service_tract_map.parquet': service_map,
        'arrival_difference_map.parquet': arrival_map,
        'sf_street_edges.parquet': street_edges,
        'sf_transit_stops.parquet': transit_stops,
    }
    for filename, data in geography.items():
        data.to_parquet(NOTEBOOK_DIR / filename, index=False)

    metadata.update(service_metadata)
    metadata['poverty_share_gap_spearman_rho'] = poverty_gap_rho
    metadata['poverty_share_gap_p_value'] = poverty_gap_p
    metadata['zip_month_count'] = zip_metadata['month_count']
    metadata.update({
        key: value for key, value in zip_metadata.items() if key != 'month_count'
    })
    metadata['reference_stop_count_2026'] = int(len(transit_stops))
    metadata['ten_minute_stop_count_2026'] = int(
        transit_stops['is_10_minute_service'].sum()
    )
    metadata['fifteen_minute_stop_count_2026'] = int(
        transit_stops['is_15_minute_service'].sum()
    )
    (NOTEBOOK_DIR / 'analysis_metadata.json').write_text(
        json.dumps(metadata, indent=2), encoding='utf-8', newline='\n'
    )
    write_notebook_manifest(tables, geography)
    print(
        f'Saved {len(tables)} cleaned tables and {len(geography)} map layers '
        f'to {NOTEBOOK_DIR}'
    )
