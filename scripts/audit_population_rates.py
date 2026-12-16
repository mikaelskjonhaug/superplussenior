from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import statsmodels.formula.api as smf


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/cleaned/notebook'
OUTPUT = ROOT / 'outputs/population_audit'


def add_population_context(table):
    table = table.copy()
    code = table['tract_geoid'].str[5:].astype(int)
    table['special_land_use'] = code.between(980000, 989999)
    table['water_only'] = code.between(990000, 999899)
    population = table['population'].where(table['population'].gt(0))
    moe = table['population_moe'].where(table['population_moe'].ge(0))
    table['population_cv_pct'] = 100 * moe / (1.645 * population)
    table['population_moe_pct'] = 100 * moe / population
    table['current_500'] = table['population'].ge(500)
    table['positive_population'] = table['population'].gt(0)
    table['positive_non_special'] = (
        table['positive_population'] & ~table['special_land_use'] & ~table['water_only']
    )
    return table


def main():
    scenarios = ['current_500', 'positive_population', 'positive_non_special']
    acs = pd.read_csv(ROOT / 'data/raw/acs_2024_sf_tract.csv', dtype={'tract_geoid': 'string'})
    context = add_population_context(acs[['tract_geoid', 'population', 'population_moe']])
    assert len(context) == 244 and context['tract_geoid'].is_unique
    access = pd.read_csv(DATA / 'tract_access_measures.csv', dtype={'tract_geoid': 'string'})
    access = access.merge(context.drop(columns=['population', 'special_land_use', 'water_only']),
                          on='tract_geoid', validate='one_to_one')
    service = pd.read_csv(DATA / 'tract_service_summary.csv', dtype={'tract_geoid': 'string'})
    service = service.merge(context.drop(columns=['population', 'special_land_use', 'water_only']),
                            on='tract_geoid', validate='one_to_one')

    monthly = pd.read_csv(ROOT / 'data/cleaned/sf_tract_month_transit.csv',
                          dtype={'tract_geoid': 'string'})
    quality = monthly.loc[monthly['data_quality_pass']].copy()
    denominator = quality['population'].where(quality['population'].gt(0))
    quality['positive_rate'] = (1000 * quality['bus_stop_count'] / denominator).round(3)
    positive_rates = quality.groupby('tract_geoid')['positive_rate'].mean()
    service['positive_rate'] = service['tract_geoid'].map(positive_rates)
    valid = service['mean_stops_per_1000_residents'].notna()
    np.testing.assert_allclose(
        service.loc[valid, 'positive_rate'], service.loc[valid, 'mean_stops_per_1000_residents'],
        rtol=1e-12, atol=1e-12,
    )
    snapshot_rates = {
        'stops_per_1000': 'stops',
        'buses_per_hour_per_1000': 'total_buses_per_hour',
        'fifteen_minute_stops_per_1000': 'fifteen_minute_stops',
    }
    for rate, numerator in snapshot_rates.items():
        positive = access[numerator] * (1000 / access['population'].where(access['population'].gt(0)))
        np.testing.assert_allclose(positive, access[rate],
                                   rtol=1e-12, atol=1e-12, equal_nan=True)
        access['positive_' + rate] = access[rate].fillna(positive)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    context.merge(access[['tract_geoid', 'stops', 'positive_stops_per_1000']],
                  on='tract_geoid', how='left', validate='one_to_one').to_csv(
                      OUTPUT / 'population_context.csv', index=False)
    summaries, correlations, coefficients, influence_rows = [], [], [], []
    outcomes = ['observed_arrivals_per_stop_per_day', 'on_time_pct']
    saved_coefficients = pd.read_csv(DATA / 'service_model_coefficients.csv')
    for scenario in scenarios:
        snapshot = access.loc[access[scenario]].copy()
        historical = service.loc[service[scenario]].copy()
        summaries.append({
            'scenario': scenario, 'eligible_tracts': int(context[scenario].sum()),
            'reference_stop_tracts': len(snapshot),
            'historical_rate_tracts': int(historical['positive_rate'].notna().sum()),
            'max_reference_stops_per_1000': snapshot['positive_stops_per_1000'].max(),
        })
        for rate in snapshot_rates:
            targets = ['median_household_income', 'poverty_rate']
            if rate == 'stops_per_1000':
                targets.append('buses_per_hour_per_stop')
            for target in targets:
                pair = snapshot[['positive_' + rate, target]].dropna()
                rho, _ = spearmanr(pair.iloc[:, 0], pair.iloc[:, 1])
                correlations.append({'scenario': scenario, 'source': 'reference_2026',
                                     'rate': rate, 'compared_with': target,
                                     'tracts': len(pair), 'spearman_rho': rho})
        for outcome in outcomes:
            pair = historical[['positive_rate', outcome]].dropna()
            rho, _ = spearmanr(pair['positive_rate'], pair[outcome])
            correlations.append({'scenario': scenario, 'source': 'historical_quality_months',
                                 'rate': 'mean_stops_per_1000_residents', 'compared_with': outcome,
                                 'tracts': len(pair), 'spearman_rho': rho})
            data = historical.dropna(subset=[outcome, 'positive_rate',
                                             'median_household_income', 'poverty_rate']).copy()
            data['access_scaled'] = data['positive_rate'] - data['positive_rate'].mean()
            data['income_per_10k'] = (data['median_household_income'] - data['median_household_income'].mean()) / 10000
            data['poverty_per_5pp'] = (data['poverty_rate'] - data['poverty_rate'].mean()) / 5
            model = smf.ols(f'{outcome} ~ access_scaled + income_per_10k + poverty_per_5pp',
                            data=data).fit(cov_type='HC3', use_t=True)
            if scenario == 'positive_population':
                original = saved_coefficients.loc[
                    saved_coefficients['outcome'].eq(outcome)
                    & saved_coefficients['access_measure'].eq('mean_stops_per_1000_residents')
                ].set_index('term').loc[model.params.index]
                np.testing.assert_allclose(model.params, original['estimate'], rtol=1e-10, atol=1e-10)
                np.testing.assert_allclose(model.bse, original['std_error'], rtol=1e-10, atol=1e-10)
                assert model.nobs == original['n'].iloc[0]
            intervals = model.conf_int()
            for term in model.params.index:
                coefficients.append({'scenario': scenario, 'outcome': outcome, 'term': term,
                                     'tracts': int(model.nobs), 'estimate': model.params[term],
                                     'ci_95_low': intervals.loc[term, 0],
                                     'ci_95_high': intervals.loc[term, 1]})
            if scenario == 'positive_population':
                data['leverage'] = model.get_influence().hat_matrix_diag
                for row in data.loc[data['special_land_use']].itertuples():
                    reduced = data.loc[data['tract_geoid'].ne(row.tract_geoid)]
                    check = smf.ols(
                        f'{outcome} ~ access_scaled + income_per_10k + poverty_per_5pp',
                        data=reduced,
                    ).fit(cov_type='HC3', use_t=True)
                    interval = check.conf_int().loc['access_scaled']
                    influence_rows.append({
                        'outcome': outcome, 'omitted_tract': row.tract_geoid,
                        'population': row.population, 'stops_per_1000': row.positive_rate,
                        'full_model_leverage': row.leverage,
                        'remaining_tracts': int(check.nobs),
                        'access_coefficient': check.params['access_scaled'],
                        'ci_95_low': interval.iloc[0], 'ci_95_high': interval.iloc[1],
                    })

    pd.DataFrame(summaries).to_csv(OUTPUT / 'scenario_summary.csv', index=False)
    pd.DataFrame(correlations).to_csv(OUTPUT / 'correlations.csv', index=False)
    pd.DataFrame(coefficients).to_csv(OUTPUT / 'model_coefficients.csv', index=False)
    pd.DataFrame(influence_rows).to_csv(OUTPUT / 'special_use_influence.csv', index=False)
    print('Scenario summary:\n', pd.DataFrame(summaries).to_string(index=False))
    print('\nPopulation uncertainty in special-use/water tracts:\n', context.loc[
        context['special_land_use'] | context['water_only'],
        ['tract_geoid', 'population', 'population_moe', 'population_cv_pct', 'current_500']
    ].to_string(index=False))
    print('\nCorrelations:\n', pd.DataFrame(correlations).to_string(index=False))
    coef = pd.DataFrame(coefficients)
    print('\nPer-resident model access coefficients:\n', coef.loc[
        coef['term'].eq('access_scaled')].to_string(index=False))
    print('\nVerified positive-population production rates, coefficients, standard errors and model samples.')
    print('\nSpecial-use leave-one-out diagnostics:\n', pd.DataFrame(influence_rows).to_string(index=False))
    print('Production files unchanged; audit results:', OUTPUT)


if __name__ == '__main__':
    main()
