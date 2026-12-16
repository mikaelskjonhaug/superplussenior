import ast
import json
import unittest
from pathlib import Path

import pandas as pd

from data_cleaning import build_dataset as dataset
from data_cleaning import prepare_analysis as analysis


ROOT = Path(__file__).resolve().parents[1]
CLEANED = ROOT / 'data/cleaned/notebook'


class NotebookDataTests(unittest.TestCase):
    def test_only_mega_notebook_remains(self):
        notebooks = list(ROOT.glob('*.ipynb')) + list((ROOT / 'notebooks').glob('*.ipynb'))
        self.assertEqual(
            [ROOT / 'notebooks/sf_income_and_arrival_analysis.ipynb'], notebooks
        )

    def test_notebook_does_not_process_data(self):
        notebook = json.loads(
            (ROOT / 'notebooks/sf_income_and_arrival_analysis.ipynb').read_text(encoding='utf-8')
        )
        processing_methods = {
            'merge', 'groupby', 'to_crs', 'dissolve', 'rank', 'read_excel',
            'to_csv', 'to_parquet', 'fit', 'corr', 'transform',
            'dropna', 'drop_duplicates', 'sort_values',
        }
        for cell in notebook['cells']:
            if cell['cell_type'] != 'code':
                continue
            source = ''.join(cell['source'])
            self.assertNotIn('data/raw', source)
            self.assertNotIn('data_cleaning', source)
            for node in ast.walk(ast.parse(source)):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    self.assertNotIn(node.func.attr, processing_methods)
                    if node.func.attr in {'read_csv', 'read_parquet'}:
                        path = node.args[0]
                        self.assertIsInstance(path, ast.BinOp)
                        self.assertEqual('DATA_DIR', path.left.id)

    def test_cdf_counts_months_with_ties(self):
        months = pd.DataFrame({
            'observed_share': [0.1, 0.2, 0.2],
            'scheduled_share': [0.1, 0.1, 0.3],
        })
        result = analysis.monthly_share_cdfs(months)
        self.assertEqual([10.0, 20.0, 30.0], result['share_pct'].tolist())
        self.assertEqual([1 / 3, 1.0, 1.0], result['observed'].tolist())
        self.assertEqual([2 / 3, 2 / 3, 1.0], result['scheduled'].tolist())
        self.assertAlmostEqual(1 / 3, result['gap'].max())
        self.assertEqual(10.0, analysis.maximum_cdf_gap(result)['share_pct'])

    def test_cdf_gap_location_ignores_rounding_noise(self):
        cdf = pd.DataFrame({
            'share_pct': [0.99, 1.06, 1.07],
            'gap': [0.2, 0.2 + 1e-16, 0.2],
        })
        self.assertEqual(0.99, analysis.maximum_cdf_gap(cdf)['share_pct'])

    def test_bracket_median_uses_the_middle_household(self):
        row = pd.Series({column: 0 for column in dataset.INCOME_BRACKET_COLUMNS})
        row['HH_INCOME_TOTAL'] = 100
        row['HH_INCOME_10_15K'] = 40
        row['HH_INCOME_20_25K'] = 60
        self.assertEqual(20833.333333333332, dataset.estimate_bracket_median(row))

    def test_arrival_shares_and_cdf_gaps(self):
        monthly = pd.DataFrame({
            'year_month': ['2022-03', '2022-03', '2022-04', '2022-04'],
            'tract_geoid': ['06075010100', '06075010200'] * 2,
            'observed_arrivals': [80, 20, 70, 30],
            'scheduled_arrivals': [75, 25, 60, 40],
            'volume_quality_pass': [True, True, True, True],
            'citywide_observed_service_days': [25, 25, 25, 25],
        })
        tables, metadata = analysis.build_arrival_tables(monthly)
        shares = tables['per_tract_monthly_shares.csv']
        self.assertEqual(4, len(shares))
        self.assertFalse(shares.duplicated(['year_month', 'tract_geoid']).any())
        for column in ['observed_share', 'scheduled_share']:
            totals = shares.groupby('year_month')[column].sum()
            self.assertTrue((totals - 1).abs().lt(1e-12).all())
        results = tables['per_tract_kl_ks_results.csv'].set_index('tract_geoid')
        selected_cdf = tables['selected_tract_monthly_cdf.csv']
        self.assertTrue(selected_cdf['observed'].is_monotonic_increasing)
        self.assertTrue(selected_cdf['scheduled'].is_monotonic_increasing)
        for tract_geoid, group in shares.groupby('tract_geoid'):
            cdf = analysis.monthly_share_cdfs(group)
            self.assertTrue(cdf['observed'].is_monotonic_increasing)
            self.assertTrue(cdf['scheduled'].is_monotonic_increasing)
            self.assertAlmostEqual(results.loc[tract_geoid, 'ks_statistic'], cdf['gap'].max())
        self.assertEqual(2, metadata['tract_count'])

    def test_zip_comparison_uses_the_quality_filter(self):
        monthly = pd.DataFrame({
            'year_month': [
                '2022-03', '2022-03', '2022-04',
                '2022-04', '2022-05', '2022-05',
            ],
            'zip_code': ['94102', '94103'] * 3,
            'observed_arrivals': [80, 20, 70, 30, 75, 25],
            'scheduled_arrivals': [75, 25, 60, 40, 70, 30],
            'volume_quality_pass': [True, True, False, False, True, True],
            'citywide_observed_service_days': [25, 25, 25, 25, 14, 14],
        })
        tables, metadata = analysis.build_arrival_tables(
            monthly, area_column='zip_code', area_name='zip'
        )
        shares = tables['per_zip_monthly_shares.csv']
        self.assertEqual(['2022-03'], shares['year_month'].unique().tolist())
        self.assertEqual(2, metadata['zip_count'])
        self.assertEqual(
            ['2022-04', '2022-05'],
            metadata['quality_flagged_months'],
        )
        self.assertIn('ks_p_value_bh', tables['per_zip_kl_ks_results.csv'])
        self.assertIn('ks_bh_05', tables['per_zip_kl_ks_results.csv'])

    def test_service_summary_uses_quality_months_and_weighted_rates(self):
        rows = []
        for index in range(12):
            tract = f'06075{index + 100:06d}'
            if index == 11:
                tract = '06075980300'
            rows.append({
                'year_month': '2022-03', 'tract_geoid': tract,
                'data_quality_pass': True, 'observed_stop_count': 2,
                'observed_service_days': 25, 'mean_delay_minutes': 1.5,
                'on_time_eligible_arrivals': 80, 'on_time_arrivals': 55 + index,
                'observed_arrivals': 100 + index * 5,
                'scheduled_arrivals': 110 + index * 4,
                'bus_stop_count': 3 + index % 4,
                'stops_per_sqmi': 6 + index % 4,
                'stops_per_1000_residents': 1.5 + (index * 7 % 11) / 20,
                'area_sqmi': 0.5,
                'quarter_mile_stop_coverage_pct_2026': 75 + index,
                'quarter_mile_10_minute_service_coverage_pct_2026': (
                    45 + (index * 7 % 13)
                ),
                'quarter_mile_15_minute_service_coverage_pct_2026': (
                    55 + (index * 7 % 13)
                ),
                'quarter_mile_stop_population_coverage_pct_2026': 80 + index,
                'quarter_mile_10_minute_service_population_coverage_pct_2026': (
                    50 + (index * 7 % 13)
                ),
                'quarter_mile_15_minute_service_population_coverage_pct_2026': (
                    60 + (index * 7 % 13)
                ),
                'acs_year': 2024, 'population': 2000,
                'median_household_income': 70000 + index * 1000,
                'median_household_income_source': (
                    'ACS B19013' if index < 10 else 'ACS B19001 bracket estimate'
                ),
                'poverty_universe': 1900, 'below_poverty': 190,
                'poverty_rate': 8 + (index * 5 % 13) / 10,
            })
        monthly = pd.DataFrame(rows)
        tract_areas = pd.DataFrame({
            'tract_geoid': monthly['tract_geoid'],
            'geometry': [None] * len(monthly),
        })
        tables, service_map, metadata = analysis.build_service_tables(
            monthly, tract_areas
        )
        summary = tables['tract_service_summary.csv'].set_index('tract_geoid')
        first = summary.iloc[0]
        self.assertEqual(100, first['observed_arrivals'])
        self.assertEqual(2, first['observed_arrivals_per_stop_per_day'])
        self.assertEqual(68.75, first['on_time_pct'])
        self.assertEqual(12, len(service_map))
        self.assertEqual(12, metadata['income_service_tract_count'])
        self.assertTrue(summary.loc['06075980300', 'special_land_use'])
        self.assertTrue(tables['service_model_summary.csv']['n'].eq(12).all())
        sensitivity = tables['population_sensitivity_coefficients.csv']
        self.assertEqual({'mean_stops_per_1000_residents'}, set(sensitivity['access_measure']))
        self.assertTrue(sensitivity.loc[sensitivity['sample'].eq('all_positive_population'), 'n'].eq(12).all())
        self.assertTrue(sensitivity.loc[sensitivity['sample'].eq('excluding_special_use'), 'n'].eq(11).all())

    def test_cleaning_audit_reports_saved_counts(self):
        monthly = pd.DataFrame({
            'year_month': ['2022-03', '2022-03'],
            'observed_arrivals': [60, 40],
            'on_time_eligible_arrivals': [55, 35],
            'scheduled_arrivals': [70, 50],
            'citywide_observed_service_days': [25, 25],
            'volume_pct_of_typical': [90.0, 90.0],
            'data_quality_pass': [True, False],
            'volume_quality_pass': [True, True],
        })
        audit = analysis.build_cleaning_audit(monthly).iloc[0]
        self.assertEqual(100, audit['retained_observations'])
        self.assertEqual(10, audit['missing_scheduled_time_retained'])
        self.assertEqual(1, audit['tract_rows_passing_quality'])
        self.assertEqual(1, audit['tract_rows_failing_quality'])


if __name__ == '__main__':
    unittest.main()
