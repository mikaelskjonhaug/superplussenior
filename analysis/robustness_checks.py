import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests

try:
    from data_cleaning import build_dataset
except ImportError:
    import build_dataset

NOTEBOOK_DIR = build_dataset.NOTEBOOK_DIR
CLEANED_DIR = build_dataset.CLEANED_DIR
INCOME = 'median_household_income'
POVERTY = 'poverty_rate'
PRIMARY_COVERAGE = 'quarter_mile_10_minute_service_population_coverage_pct_2026'
OUTCOMES = ['observed_arrivals_per_stop_per_day', 'on_time_pct']


def spearman_row(data, first, second, source):
    complete = data[[first, second]].dropna().astype(float)
    rho, p_value = spearmanr(complete[first], complete[second])
    return {
        'source': source,
        'first_variable': first,
        'second_variable': second,
        'spearman_rho': rho,
        'p_value': p_value,
        'tract_count': len(complete),
    }


def correlation_family(service, access):
    rows = []
    service_pairs = [
        (INCOME, 'observed_arrivals_per_stop_per_day'),
        (INCOME, 'on_time_pct'),
        (POVERTY, 'observed_arrivals_per_stop_per_day'),
        (POVERTY, 'on_time_pct'),
        (INCOME, PRIMARY_COVERAGE),
        (POVERTY, PRIMARY_COVERAGE),
    ]
    for first, second in service_pairs:
        rows.append(spearman_row(service, first, second, 'tract_service_summary'))

    access_measures = [
        'stops_per_1000',
        'buses_per_hour_per_stop',
        'buses_per_hour_per_1000',
        'ten_minute_stops_per_1000',
        'fifteen_minute_stops_per_1000',
        'pct_stops_sidewalk_both_sides',
        'pct_sidewalk_unknown',
    ]
    for measure in access_measures:
        for socioeconomic in [INCOME, POVERTY]:
            rows.append(spearman_row(access, measure, socioeconomic, 'tract_access_measures'))

    table = pd.DataFrame(rows)
    rejected, adjusted, _, _ = multipletests(table['p_value'], method='fdr_bh')
    table['q_value_bh'] = adjusted
    table['significant_after_bh'] = rejected
    return table


def model_data(service, outcome):
    columns = [PRIMARY_COVERAGE, INCOME, POVERTY, outcome]
    data = service.dropna(subset=columns).copy().reset_index(drop=True)
    data['access_scaled'] = (data[PRIMARY_COVERAGE] - data[PRIMARY_COVERAGE].mean()) / 10
    data['income_per_10k'] = (data[INCOME] - data[INCOME].mean()) / 10_000
    data['poverty_per_5pp'] = (data[POVERTY] - data[POVERTY].mean()) / 5
    return data


def fit(data, outcome):
    formula = f'{outcome} ~ access_scaled + income_per_10k + poverty_per_5pp'
    return smf.ols(formula, data=data).fit(cov_type='HC3', use_t=True)


def monthly_dependence(monthly_shares):
    gaps = monthly_shares.sort_values('year_month').groupby('tract_geoid')
    autocorrelation = gaps['share_gap_pp'].apply(lambda values: values.autocorr(1))
    return pd.DataFrame([{
        'outcome': 'monthly arrival share gap',
        'check': 'median lag-1 autocorrelation',
        'value': autocorrelation.median(),
        'n': int(autocorrelation.notna().sum()),
    }])


def threshold_sensitivity(monthly, service):
    rows = []
    months = monthly.drop_duplicates('year_month')
    for cutoff in range(40, 90, 10):
        excluded = months.loc[months['volume_pct_of_typical'] < cutoff, 'year_month'].tolist()
        rows.append({
            'check': 'volume cutoff (% of typical)',
            'setting': cutoff,
            'result': 'months failing the volume check: ' + ', '.join(excluded),
        })

    for minimum in [0, 250, 500, 1000]:
        data = service[service['population'] >= minimum]
        pairs = [
            (POVERTY, 'on_time_pct'),
            (INCOME, 'observed_arrivals_per_stop_per_day'),
        ]
        for first, second in pairs:
            result = spearman_row(data, first, second, 'minimum population')
            rows.append({
                'check': f'minimum population: {first} vs {second}',
                'setting': minimum,
                'result': round(result['spearman_rho'], 3),
                'n': result['tract_count'],
            })

    without_top = service[service[INCOME] < 250_001]
    for outcome in OUTCOMES:
        for label, data in [('all tracts', service), ('without top-coded income', without_top)]:
            model = fit(model_data(data, outcome), outcome)
            for term in ['access_scaled', 'income_per_10k']:
                low, high = model.conf_int().loc[term]
                rows.append({
                    'check': f'top-coded income: {outcome}, {term}',
                    'setting': label,
                    'result': f'{model.params[term]:.2f} [{low:.2f}, {high:.2f}]',
                    'n': int(model.nobs),
                })
    return pd.DataFrame(rows)


def model_sensitivity_rows(service):
    specifications = [
        ('primary service quantity', 'observed_arrivals_per_stop_per_day', service),
        ('primary schedule adherence', 'on_time_pct', service),
        (
            'schedule-normalized service quantity',
            'observed_arrivals_pct_of_scheduled',
            service,
        ),
        (
            'official ACS income only: service quantity',
            'observed_arrivals_per_stop_per_day',
            service[service['median_household_income_source'].eq('ACS B19013')],
        ),
        (
            'official ACS income only: schedule adherence',
            'on_time_pct',
            service[service['median_household_income_source'].eq('ACS B19013')],
        ),
    ]
    labels = {
        'access_scaled': 'Frequent-service population coverage (+10 points)',
        'income_per_10k': 'Median household income (+$10,000)',
        'poverty_per_5pp': 'Poverty rate (+5 points)',
    }
    rows = []
    for specification, outcome, sample in specifications:
        data = model_data(sample, outcome)
        model = fit(data, outcome)
        intervals = model.conf_int()
        for term, label in labels.items():
            rows.append({
                'specification': specification,
                'outcome': outcome,
                'term': term,
                'term_label': label,
                'estimate': model.params[term],
                'ci_95_low': intervals.loc[term, 0],
                'ci_95_high': intervals.loc[term, 1],
                'p_value': model.pvalues[term],
                'n': int(model.nobs),
                'r_squared': model.rsquared,
                'standard_errors': 'HC3',
            })
    return pd.DataFrame(rows)


def main():
    service = pd.read_csv(NOTEBOOK_DIR / 'tract_service_summary.csv', dtype={'tract_geoid': 'string'})
    access = pd.read_csv(NOTEBOOK_DIR / 'tract_access_measures.csv', dtype={'tract_geoid': 'string'})
    monthly = pd.read_csv(CLEANED_DIR / 'sf_tract_month_transit.csv', dtype={'tract_geoid': 'string'})
    shares = pd.read_csv(NOTEBOOK_DIR / 'per_tract_monthly_shares.csv', dtype={'tract_geoid': 'string'})

    tables = {
        'correlations_bh.csv': correlation_family(service, access),
        'monthly_dependence.csv': monthly_dependence(shares),
        'threshold_sensitivity.csv': threshold_sensitivity(monthly, service),
        'model_sensitivity_checks.csv': model_sensitivity_rows(service),
    }
    for name, table in tables.items():
        table.to_csv(NOTEBOOK_DIR / name, index=False)
    print(f'Saved {len(tables)} robustness tables to {NOTEBOOK_DIR}')


if __name__ == '__main__':
    main()
