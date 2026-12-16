import unittest

import pandas as pd

from scripts.audit_population_rates import add_population_context


class PopulationAuditTests(unittest.TestCase):
    def test_geographic_classification_is_independent_of_population(self):
        source = pd.DataFrame({
            'tract_geoid': ['06075010101', '06075980200', '06075980600', '06075990100'],
            'population': [100, 160, 1295, 0],
            'population_moe': [20, 12, 182, 14],
        })
        result = add_population_context(source)
        self.assertEqual([False, True, True, False], result['special_land_use'].tolist())
        self.assertEqual([False, False, False, True], result['water_only'].tolist())
        self.assertEqual([False, False, True, False], result['current_500'].tolist())
        self.assertEqual([True, True, True, False], result['positive_population'].tolist())
        self.assertEqual([True, False, False, False], result['positive_non_special'].tolist())
        self.assertEqual(len(source), len(result))
        self.assertNotIn('special_land_use', source.columns)

    def test_cv_uses_acs_moe_without_inventing_a_reliability_cutoff(self):
        source = pd.DataFrame({
            'tract_geoid': ['06075010101', '06075010102', '06075010103'],
            'population': [160, 0, float('nan')],
            'population_moe': [12, 14, 10],
        })
        result = add_population_context(source)
        self.assertAlmostEqual(100 * 12 / (1.645 * 160), result.loc[0, 'population_cv_pct'])
        self.assertTrue(result.loc[[1, 2], 'population_cv_pct'].isna().all())
        self.assertFalse(result.loc[2, 'positive_population'])


if __name__ == '__main__':
    unittest.main()
