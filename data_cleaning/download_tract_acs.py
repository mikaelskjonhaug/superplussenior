import csv
import io
import urllib.request
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'data/raw/acs_2024_sf_tract.csv'
BASE_URL = (
    'https://www2.census.gov/programs-surveys/acs/summary_file/'
    '2024/table-based-SF/data/5YRData/'
)
TABLES = {
    'B01003': ['B01003_E001', 'B01003_M001'],
    'B19013': ['B19013_E001', 'B19013_M001'],
    'B17001': ['B17001_E001', 'B17001_M001', 'B17001_E002', 'B17001_M002'],
}


def read_sf_tracts(table, columns):
    url = BASE_URL + f'acsdt5y2024-{table.lower()}.dat'
    rows = []
    with urllib.request.urlopen(url) as response:
        text = io.TextIOWrapper(response, encoding='utf-8')
        reader = csv.DictReader(text, delimiter='|')
        for row in reader:
            if row['GEO_ID'].startswith('1400000US06075'):
                values = {'tract_geoid': row['GEO_ID'][-11:]}
                for column in columns:
                    values[column] = row[column]
                rows.append(values)
    print(f'{table}: retained {len(rows)} San Francisco tracts')
    return pd.DataFrame(rows)


def main():
    tables = [read_sf_tracts(table, columns) for table, columns in TABLES.items()]
    data = tables[0]
    for table in tables[1:]:
        data = data.merge(table, on='tract_geoid', how='outer', validate='one_to_one')

    data = data.rename(columns={
        'B01003_E001': 'population',
        'B01003_M001': 'population_moe',
        'B19013_E001': 'median_household_income',
        'B19013_M001': 'median_household_income_moe',
        'B17001_E001': 'poverty_universe',
        'B17001_M001': 'poverty_universe_moe',
        'B17001_E002': 'below_poverty',
        'B17001_M002': 'below_poverty_moe',
    })
    value_columns = [column for column in data.columns if column != 'tract_geoid']
    data[value_columns] = data[value_columns].apply(pd.to_numeric, errors='coerce')
    data[value_columns] = data[value_columns].mask(data[value_columns] < 0)
    data.insert(1, 'acs_year', 2024)
    data.insert(2, 'acs_period', '2020-2024')
    data['poverty_rate'] = 100 * data['below_poverty'] / data['poverty_universe']
    data = data.sort_values('tract_geoid').reset_index(drop=True)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUTPUT, index=False)
    print(f'Saved {OUTPUT}: {len(data)} tracts')


if __name__ == '__main__':
    main()
