import unittest
from unittest.mock import patch

import pandas as pd

from data_cleaning import access_measures as access


class AccessMeasureTests(unittest.TestCase):
    def test_positive_population_rates_without_dropping_tracts(self):
        tract_ids = ['06075990100', '06075980300', '06075010100',
                     '06075010200', '06075010300']
        stops = pd.DataFrame({
            'tract_geoid': tract_ids,
            'stop_id': ['s0', 's1', 's2', 's3', 's4'],
            'is_10_minute_service': [False] * 5,
            'is_15_minute_service': [True] * 5,
            'buses_per_hour': [4.0] * 5,
            'sidewalk_record': ['both sides'] * 5,
            'sidewalk_street_match': [True] * 5,
            'sidewalk_match_distance_m': [5.0] * 5,
        })
        acs = pd.DataFrame({
            'tract_geoid': tract_ids,
            'population': [0, 499, 500, 1000, float('nan')],
            'median_household_income': [80000.0] * 5,
            'poverty_rate': [10.0] * 5,
        })
        with patch.object(access.pd, 'read_csv', return_value=acs):
            result = access.summarize_by_tract(stops).set_index('tract_geoid')

        self.assertEqual(set(tract_ids), set(result.index))
        self.assertTrue(result['stops'].eq(1).all())
        self.assertTrue(result['buses_per_hour_per_stop'].eq(4).all())
        self.assertTrue(result['pct_stops_sidewalk_both_sides'].eq(100).all())
        per_resident = [
            'stops_per_1000', 'buses_per_hour_per_1000',
            'fifteen_minute_stops_per_1000',
        ]
        self.assertTrue(result.loc[[tract_ids[0], tract_ids[4]], per_resident].isna().all().all())
        self.assertAlmostEqual(1000 / 499, result.loc[tract_ids[1], 'stops_per_1000'])
        self.assertEqual([2.0, 8.0, 2.0], result.loc[tract_ids[2], per_resident].tolist())
        self.assertEqual([1.0, 4.0, 1.0], result.loc[tract_ids[3], per_resident].tolist())
        self.assertEqual(0.0, result.loc[tract_ids[3], 'ten_minute_stops_per_1000'])
        self.assertTrue(result.loc[tract_ids[1], 'special_land_use'])
        self.assertTrue(result.loc[tract_ids[0], 'water_only'])


if __name__ == '__main__':
    unittest.main()
