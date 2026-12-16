import unittest

import numpy as np
import pandas as pd

from analysis import robustness_checks as checks


class RobustnessCheckTests(unittest.TestCase):
    def test_correlation_family_corrects_all_twenty_tests_together(self):
        rng = np.random.default_rng(1)
        tracts = [f'06075{index:06d}' for index in range(40)]
        service = pd.DataFrame({
            'tract_geoid': tracts,
            'median_household_income': rng.normal(100_000, 30_000, 40),
            'poverty_rate': rng.uniform(2, 40, 40),
            'observed_arrivals_per_stop_per_day': rng.normal(100, 20, 40),
            'on_time_pct': rng.normal(50, 5, 40),
            checks.PRIMARY_COVERAGE: rng.uniform(0, 100, 40),
        })
        access = service[['tract_geoid', 'median_household_income', 'poverty_rate']].copy()
        for column in [
            'stops_per_1000',
            'buses_per_hour_per_stop',
            'buses_per_hour_per_1000',
            'ten_minute_stops_per_1000',
            'fifteen_minute_stops_per_1000',
            'pct_stops_sidewalk_both_sides',
            'pct_sidewalk_unknown',
        ]:
            access[column] = rng.uniform(0, 10, 40)

        table = checks.correlation_family(service, access)

        self.assertEqual(20, len(table))
        self.assertTrue(table['tract_count'].eq(40).all())
        self.assertTrue((table['q_value_bh'] >= table['p_value'] - 1e-12).all())

    def test_model_sensitivity_includes_normalized_and_official_income_models(self):
        rng = np.random.default_rng(2)
        count = 30
        service = pd.DataFrame({
            checks.PRIMARY_COVERAGE: rng.uniform(0, 100, count),
            'median_household_income': rng.normal(100_000, 20_000, count),
            'median_household_income_source': (
                ['ACS B19013'] * 24 + ['ACS B19001 bracket estimate'] * 6
            ),
            'poverty_rate': rng.uniform(2, 30, count),
            'observed_arrivals_per_stop_per_day': rng.normal(80, 10, count),
            'observed_arrivals_pct_of_scheduled': rng.normal(90, 5, count),
            'on_time_pct': rng.normal(50, 4, count),
        })
        result = checks.model_sensitivity_rows(service)
        self.assertEqual(15, len(result))
        normalized = result[
            result['outcome'].eq('observed_arrivals_pct_of_scheduled')
        ]
        self.assertEqual(3, len(normalized))
        official = result[result['specification'].str.startswith('official')]
        self.assertTrue(official['n'].eq(24).all())


if __name__ == '__main__':
    unittest.main()
