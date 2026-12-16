import unittest

import pandas as pd

from analysis.make_interactive_maps import annual_schedule_adherence, tract_label


class InteractiveMapTests(unittest.TestCase):
    def test_annual_adherence_uses_quality_rows_and_summed_counts(self):
        monthly = pd.DataFrame({
            'tract_geoid': ['06075010101'] * 3,
            'year_month': ['2022-03', '2022-04', '2022-05'],
            'data_quality_pass': [True, True, False],
            'on_time_arrivals': [1, 9, 100],
            'on_time_eligible_arrivals': [2, 10, 100],
        })

        annual = annual_schedule_adherence(monthly).iloc[0]

        self.assertEqual(2, annual['months'])
        self.assertEqual(10, annual['on_time_arrivals'])
        self.assertEqual(12, annual['eligible_arrivals'])
        self.assertAlmostEqual(100 * 10 / 12, annual['schedule_adherence'])

    def test_tract_label_removes_the_state_and_county_prefix(self):
        self.assertEqual('101.01', tract_label('06075010101'))


if __name__ == '__main__':
    unittest.main()
