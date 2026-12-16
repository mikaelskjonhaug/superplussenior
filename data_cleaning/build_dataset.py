import argparse
import json
import zipfile
from pathlib import Path

import geopandas as gpd
import pandas as pd
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / 'data' / 'raw'
CLEANED_DIR = ROOT / 'data' / 'cleaned'
TRACT_MONTHLY_DIR = RAW_DIR / 'transit_tract_monthly'
CLEANING_AUDIT_DIR = RAW_DIR / 'transit_cleaning_audit'
GTFS_DIR = RAW_DIR / 'SFMTA_GTFS_20260829_20270115v2'
ACS_FILE = RAW_DIR / 'acs_2024_sf_tract.csv'
SCHEDULE_FILE = CLEANED_DIR / 'sf_tract_month_schedule_sfmta_history.csv'
ZIP_MONTH_FILE = RAW_DIR / 'sf_zip_month_transit_comparison.csv'
STREET_FILE = RAW_DIR / 'sf_walk_network_edges.parquet'
BLOCK_POPULATION_FILE = RAW_DIR / 'sf_2020_census_blocks.json'

START_MONTH = '2022-03'
END_MONTH = '2026-09'
MIN_OBSERVED_DAYS = 20
MIN_VOLUME_PCT = 70
CHUNK_SIZE = 250_000
WALK_DISTANCE_MILES = 0.25
MORNING_PEAK_HOURS = {7, 8}
WEEKDAY_SERVICE_IDS = {'M11', 'M21'}
TEN_MINUTE_BUSES_PER_HOUR = 6
FIFTEEN_MINUTE_BUSES_PER_HOUR = 4
TRANSIT_CACHE_VERSION = 3

NOTEBOOK_DIR = CLEANED_DIR / 'notebook'
ACS_BRACKET_DIR = RAW_DIR / 'ACS_houshold_brackets'
BLOCK_GROUP_BOUNDARY_FILE = ACS_BRACKET_DIR / 'tl_2024_06_bg.zip'
ACS_BLOCK_GROUP_YEAR = 2024
SCHEDULE_SOURCE_DIR = RAW_DIR / 'sfmta_schedule_sources'
STUDY_START_MONTH = START_MONTH
STUDY_END_MONTH = END_MONTH
BUS_ROUTE_TYPES = {3, 11}
SF_AGENCY_IDS = {'SF', 'SFMTA'}
FALLBACK_MONTHS = {'2022-08', '2022-09', '2022-10', '2022-11', '2022-12'}

INCOME_BRACKET_COLUMNS = [
    'HH_INCOME_LT_10K', 'HH_INCOME_10_15K',
    'HH_INCOME_15_20K', 'HH_INCOME_20_25K',
    'HH_INCOME_25_30K', 'HH_INCOME_30_35K',
    'HH_INCOME_35_40K', 'HH_INCOME_40_45K',
    'HH_INCOME_45_50K', 'HH_INCOME_50_60K',
    'HH_INCOME_60_75K', 'HH_INCOME_75_100K',
    'HH_INCOME_100_125K', 'HH_INCOME_125_150K',
    'HH_INCOME_150_200K', 'HH_INCOME_GTE_200K'
]

INCOME_BRACKET_BOUNDS = [
    ('HH_INCOME_LT_10K', 0, 10_000),
    ('HH_INCOME_10_15K', 10_000, 15_000),
    ('HH_INCOME_15_20K', 15_000, 20_000),
    ('HH_INCOME_20_25K', 20_000, 25_000),
    ('HH_INCOME_25_30K', 25_000, 30_000),
    ('HH_INCOME_30_35K', 30_000, 35_000),
    ('HH_INCOME_35_40K', 35_000, 40_000),
    ('HH_INCOME_40_45K', 40_000, 45_000),
    ('HH_INCOME_45_50K', 45_000, 50_000),
    ('HH_INCOME_50_60K', 50_000, 60_000),
    ('HH_INCOME_60_75K', 60_000, 75_000),
    ('HH_INCOME_75_100K', 75_000, 100_000),
    ('HH_INCOME_100_125K', 100_000, 125_000),
    ('HH_INCOME_125_150K', 125_000, 150_000),
    ('HH_INCOME_150_200K', 150_000, 200_000),
    ('HH_INCOME_GTE_200K', 200_000, None),
]


def month_range(start, end):
    return pd.period_range(start, end, freq='M').astype(str).tolist()


def add_tract_flags(table):
    table = table.copy()
    code = table['tract_geoid'].str[5:].astype(int)
    table['special_land_use'] = code.between(980000, 989999)
    table['water_only'] = code.between(990000, 999899)
    return table


def estimate_bracket_median(row):
    households = row['HH_INCOME_TOTAL']
    if pd.isna(households) or households <= 0:
        return np.nan
    midpoint = households / 2
    cumulative = 0
    for column, lower, upper in INCOME_BRACKET_BOUNDS:
        count = row[column]
        if pd.isna(count):
            count = 0
        if count > 0 and cumulative + count >= midpoint:
            if upper is None:
                return np.nan
            position = (midpoint - cumulative) / count
            return lower + position * (upper - lower)
        cumulative += count
    return np.nan


def load_tract_areas():
    areas = gpd.read_file(f'zip://{BLOCK_GROUP_BOUNDARY_FILE}')
    areas = areas[areas['COUNTYFP'] == '075'].copy()
    areas['tract_geoid'] = areas['GEOID'].str[:11]
    areas = areas.dissolve(by='tract_geoid', as_index=False).to_crs('EPSG:7131')
    areas['area_sqmi'] = areas.geometry.area / (1609.344**2)
    return areas


def get_bus_routes(routes):
    route_type = pd.to_numeric(routes['route_type'], errors='coerce')
    agency = routes['agency_id'].fillna('').str.upper()
    keep = route_type.isin(BUS_ROUTE_TYPES) & agency.isin(SF_AGENCY_IDS)
    bus_routes = set(routes.loc[keep, 'route_id'].dropna().astype(str))
    return bus_routes


def build_walk_coverage(tract_areas):
    routes = pd.read_csv(GTFS_DIR / 'routes.txt', dtype='string')
    trips = pd.read_csv(GTFS_DIR / 'trips.txt', dtype='string')
    bus_routes = get_bus_routes(routes)
    bus_trips = set(trips.loc[trips['route_id'].isin(bus_routes), 'trip_id'])
    weekday_bus_trips = set(trips.loc[
        trips['route_id'].isin(bus_routes)
        & trips['service_id'].isin(WEEKDAY_SERVICE_IDS),
        'trip_id',
    ])
    bus_stops = set()
    peak_counts = []
    chunks = pd.read_csv(
        GTFS_DIR / 'stop_times.txt',
        dtype='string',
        usecols=['trip_id', 'stop_id', 'arrival_time'],
        chunksize=CHUNK_SIZE,
    )
    for chunk in chunks:
        bus_stops.update(
            chunk.loc[chunk['trip_id'].isin(bus_trips), 'stop_id'].dropna()
        )
        weekday = chunk[chunk['trip_id'].isin(weekday_bus_trips)].copy()
        hours = pd.to_numeric(
            weekday['arrival_time'].str.split(':').str[0],
            errors='coerce',
        )
        peak = weekday[hours.isin(MORNING_PEAK_HOURS)]
        peak_counts.append(peak.groupby('stop_id').size())
    peak_counts = pd.concat(peak_counts, axis=1).fillna(0).sum(axis=1)
    service_hours = len(WEEKDAY_SERVICE_IDS) * len(MORNING_PEAK_HOURS)
    buses_per_hour = peak_counts / service_hours
    ten_minute_stops = set(
        buses_per_hour[buses_per_hour >= TEN_MINUTE_BUSES_PER_HOUR].index
    )
    fifteen_minute_stops = set(
        buses_per_hour[buses_per_hour >= FIFTEEN_MINUTE_BUSES_PER_HOUR].index
    )
    stops = pd.read_csv(
        GTFS_DIR / 'stops.txt',
        dtype='string',
        usecols=['stop_id', 'stop_lon', 'stop_lat'],
    )
    stops = stops[stops['stop_id'].isin(bus_stops)]
    stop_count = len(stops)
    stops['stop_lon'] = pd.to_numeric(stops['stop_lon'], errors='coerce')
    stops['stop_lat'] = pd.to_numeric(stops['stop_lat'], errors='coerce')
    stops = stops.dropna(subset=['stop_lon', 'stop_lat'])
    print(
        f'Reference bus stops retained: {len(stops):,}; '
        f'invalid coordinates removed: {stop_count - len(stops):,}; '
        f'10-minute stops: {len(ten_minute_stops):,}; '
        f'15-minute stops: {len(fifteen_minute_stops):,}'
    )
    stops['buses_per_hour'] = stops['stop_id'].map(buses_per_hour).fillna(0)
    stops['is_10_minute_service'] = stops['stop_id'].isin(ten_minute_stops)
    stops['is_15_minute_service'] = stops['stop_id'].isin(fifteen_minute_stops)
    points = gpd.GeoDataFrame(
        stops[[
            'stop_id', 'buses_per_hour', 'is_10_minute_service',
            'is_15_minute_service',
        ]].copy(),
        geometry=gpd.points_from_xy(stops['stop_lon'], stops['stop_lat']),
        crs='EPSG:4326',
    ).to_crs(tract_areas.crs)
    buffer_distance = WALK_DISTANCE_MILES * 1609.344
    covered_area = points.geometry.buffer(buffer_distance).union_all()
    coverage = tract_areas.geometry.intersection(covered_area).area
    ten_minute_points = points[points['is_10_minute_service']]
    ten_minute_area = ten_minute_points.geometry.buffer(buffer_distance).union_all()
    ten_minute_coverage = tract_areas.geometry.intersection(ten_minute_area).area
    fifteen_minute_points = points[points['is_15_minute_service']]
    fifteen_minute_area = (
        fifteen_minute_points.geometry.buffer(buffer_distance).union_all()
    )
    fifteen_minute_coverage = tract_areas.geometry.intersection(
        fifteen_minute_area
    ).area
    result = tract_areas[['tract_geoid']].copy()
    result['quarter_mile_stop_coverage_pct_2026'] = (
        100 * coverage / tract_areas.geometry.area
    )
    result['quarter_mile_10_minute_service_coverage_pct_2026'] = (
        100 * ten_minute_coverage / tract_areas.geometry.area
    )
    result['quarter_mile_15_minute_service_coverage_pct_2026'] = (
        100 * fifteen_minute_coverage / tract_areas.geometry.area
    )
    block_source = json.loads(BLOCK_POPULATION_FILE.read_text(encoding='utf-8'))
    blocks = pd.DataFrame([
        feature['attributes'] for feature in block_source['features']
    ])
    blocks['tract_geoid'] = '06075' + blocks['TRACT'].astype(str).str.zfill(6)
    blocks['population_2020'] = pd.to_numeric(blocks['POP100'])
    blocks = gpd.GeoDataFrame(
        blocks,
        geometry=gpd.points_from_xy(
            pd.to_numeric(blocks['INTPTLON']),
            pd.to_numeric(blocks['INTPTLAT']),
        ),
        crs='EPSG:4326',
    ).to_crs(tract_areas.crs)
    population = blocks.groupby('tract_geoid')['population_2020'].sum()
    population_buffers = {
        'quarter_mile_stop_population_coverage_pct_2026': covered_area,
        'quarter_mile_10_minute_service_population_coverage_pct_2026': (
            ten_minute_area
        ),
        'quarter_mile_15_minute_service_population_coverage_pct_2026': (
            fifteen_minute_area
        ),
    }
    for column, buffer_area in population_buffers.items():
        covered = blocks.loc[
            blocks.geometry.within(buffer_area)
        ].groupby('tract_geoid')['population_2020'].sum()
        result[column] = (
            100
            * result['tract_geoid'].map(covered).fillna(0)
            / result['tract_geoid'].map(population).replace(0, pd.NA)
        )
    population_total = int(blocks['population_2020'].sum())
    print(
        f'Census population points retained: {len(blocks):,}; '
        f'2020 population: {population_total:,}'
    )
    return result, points


def load_checkpoints():
    files = sorted(TRACT_MONTHLY_DIR.glob('transit_*.csv'))
    if not files:
        print('Cleaned monthly checkpoints: 0 rows (no saved files found)')
        return pd.DataFrame()
    frames = [pd.read_csv(path, dtype={'tract_geoid': 'string'}) for path in files]
    data = pd.concat(frames, ignore_index=True)
    if (
        'cache_version' not in data
        or not data['cache_version'].eq(TRANSIT_CACHE_VERSION).all()
    ):
        print('Monthly transit checkpoints use an older cleaning definition')
        return pd.DataFrame()
    data = data.drop(columns='cache_version')
    valid_months = month_range(START_MONTH, END_MONTH)
    data = data[data['year_month'].isin(valid_months)]
    row_count = len(data)
    data = data.drop_duplicates(['year_month', 'tract_geoid'])
    observed = int(data['observed_arrivals'].sum())
    eligible = int(data['on_time_eligible_arrivals'].sum())
    print(
        f'Checkpoint rows retained: {len(data):,}; '
        f'duplicate tract-months removed: {row_count - len(data):,}'
    )
    print(
        f'511 observations retained: {observed:,}; '
        f'eligible for schedule adherence: {eligible:,}; '
        f'without a scheduled time: {observed - eligible:,}'
    )
    return data


def build_dataset(transit, schedule, tract_areas, walk_coverage, acs):
    rows = []
    for month in sorted(transit['year_month'].unique()):
        for tract_geoid in sorted(tract_areas['tract_geoid']):
            rows.append({'year_month': month, 'tract_geoid': tract_geoid})

    data = pd.DataFrame(rows)
    tract_count = data['tract_geoid'].nunique()
    month_count = data['year_month'].nunique()
    print(
        f'Complete tract-month grid: {tract_count:,} tracts x '
        f'{month_count:,} months = {len(data):,} rows; '
        f'observed checkpoint rows: {len(transit):,}; '
        f'missing combinations added: {len(data) - len(transit):,}'
    )
    data = data.merge(transit, on=['year_month', 'tract_geoid'], how='left')
    data = data.merge(schedule, on=['year_month', 'tract_geoid'], how='left')
    data = data.merge(walk_coverage, on='tract_geoid', how='left')
    data = data.merge(acs, on='tract_geoid', how='left')
    data = add_tract_flags(data)

    count_columns = [
        'observed_stop_count',
        'observed_service_days',
        'observed_arrivals',
        'on_time_eligible_arrivals',
        'on_time_arrivals',
    ]
    for column in count_columns:
        data[column] = data[column].fillna(0).astype(int)

    active_stops = data['observed_stop_count'].replace(0, pd.NA)
    service_days = data['observed_service_days'].replace(0, pd.NA)
    scheduled_stops = data['bus_stop_count'].replace(0, pd.NA)
    scheduled_arrivals = data['scheduled_arrivals'].replace(0, pd.NA)
    population = data['population'].where(data['population'].gt(0))
    data['observed_to_scheduled_stop_pct'] = (
        100 * data['observed_stop_count'] / scheduled_stops
    )
    data['observed_arrivals_per_stop_per_day'] = (
        data['observed_arrivals'] / active_stops / service_days
    )
    data['stops_per_1000_residents'] = 1000 * data['bus_stop_count'] / population
    data['observed_arrival_gap'] = (
        data['observed_arrivals'] - data['scheduled_arrivals']
    )
    data['observed_arrival_gap_pct'] = (
        100 * data['observed_arrival_gap'] / scheduled_arrivals
    )
    data['observed_arrivals_pct_of_scheduled'] = (
        100 * data['observed_arrivals'] / scheduled_arrivals
    )
    data['coverage_days_quality_pass'] = (
        data['observed_service_days'].ge(MIN_OBSERVED_DAYS)
        & data['observed_stop_count'].gt(0)
        & data['on_time_eligible_arrivals'].gt(0)
    )

    monthly_volume = data.groupby('year_month', as_index=False).agg(
        citywide_observed_arrivals=('observed_arrivals', 'sum'),
        citywide_observed_service_days=('observed_service_days', 'median'),
    )
    monthly_volume['citywide_arrivals_per_service_day'] = (
        monthly_volume['citywide_observed_arrivals']
        / monthly_volume['citywide_observed_service_days']
    )
    complete_months = monthly_volume['citywide_observed_service_days'].ge(
        MIN_OBSERVED_DAYS
    )
    typical_volume = monthly_volume.loc[
        complete_months, 'citywide_arrivals_per_service_day'
    ].median()
    monthly_volume['volume_pct_of_typical'] = (
        100 * monthly_volume['citywide_arrivals_per_service_day'] / typical_volume
    )
    monthly_volume['volume_quality_pass'] = monthly_volume['volume_pct_of_typical'].ge(
        MIN_VOLUME_PCT
    )
    data = data.merge(monthly_volume, on='year_month', how='left')
    data['data_quality_pass'] = (
        data['coverage_days_quality_pass'] & data['volume_quality_pass']
    )
    quality_rows = data['data_quality_pass'].sum()
    service_day_failures = (~data['coverage_days_quality_pass']).sum()
    volume_failures = (~data['volume_quality_pass']).sum()
    missing_income = data['median_household_income'].isna().sum()
    duplicates = data.duplicated(['year_month', 'tract_geoid']).sum()
    print(
        f'Quality checks: {quality_rows:,} of {len(data):,} tract-months passed; '
        f'{service_day_failures:,} failed service days; '
        f'{volume_failures:,} failed volume; {missing_income:,} missing income; '
        f'{duplicates:,} duplicates'
    )

    numeric_columns = data.select_dtypes(include='number').columns
    data[numeric_columns] = data[numeric_columns].round(3)
    return data.sort_values(['year_month', 'tract_geoid']).reset_index(drop=True)


def build_income_tables():
    sum_columns = ['HH_INCOME_TOTAL'] + INCOME_BRACKET_COLUMNS
    read_columns = ['GEOID', 'YEAR_END'] + sum_columns
    tables = []
    for file in sorted(ACS_BRACKET_DIR.glob('*.parquet')):
        table = pd.read_parquet(
            file,
            columns=read_columns,
            filters=[('STATE_FIPS', '==', '06'), ('COUNTY_FIPS', '==', '075')],
        )
        tables.append(table)

    brackets = pd.concat(tables, ignore_index=True)
    brackets['tract_geoid'] = brackets['GEOID'].astype('string').str[-12:].str[:11]
    brackets['year'] = pd.to_numeric(brackets['YEAR_END'], errors='coerce')
    for column in sum_columns:
        brackets[column] = pd.to_numeric(brackets[column], errors='coerce')

    by_tract_year = brackets.groupby(
        ['year', 'tract_geoid'], as_index=False
    )[sum_columns].sum()
    under_25k = INCOME_BRACKET_COLUMNS[:4]
    under_50k = INCOME_BRACKET_COLUMNS[:9]
    over_100k = INCOME_BRACKET_COLUMNS[12:]
    households = by_tract_year['HH_INCOME_TOTAL'].replace(0, pd.NA)
    by_tract_year['acs_share_under_25k'] = by_tract_year[under_25k].sum(axis=1) / households
    by_tract_year['acs_share_under_50k'] = by_tract_year[under_50k].sum(axis=1) / households
    by_tract_year['acs_share_over_100k'] = by_tract_year[over_100k].sum(axis=1) / households
    by_tract_year['acs_share_over_200k'] = by_tract_year['HH_INCOME_GTE_200K'] / households

    tract_context = pd.read_csv(ACS_FILE, dtype={'tract_geoid': 'string'})
    bracket_context = by_tract_year[
        by_tract_year['year'] == ACS_BLOCK_GROUP_YEAR
    ].copy()
    bracket_context['bracket_median_household_income'] = bracket_context.apply(
        estimate_bracket_median, axis=1
    )
    tract_context = tract_context.merge(
        bracket_context,
        on='tract_geoid',
        how='left',
        validate='one_to_one',
    )
    tract_context['official_median_household_income'] = (
        tract_context['median_household_income']
    )
    tract_context['median_household_income_source'] = 'ACS B19013'
    missing_official = tract_context['median_household_income'].isna()
    has_estimate = tract_context['bracket_median_household_income'].notna()
    use_bracket_estimate = missing_official & has_estimate
    tract_context.loc[
        use_bracket_estimate, 'median_household_income'
    ] = tract_context.loc[
        use_bracket_estimate, 'bracket_median_household_income'
    ]
    tract_context.loc[
        use_bracket_estimate, 'median_household_income_source'
    ] = 'Estimated from ACS income brackets'
    tract_context.loc[
        missing_official & ~has_estimate, 'median_household_income_source'
    ] = 'Missing: no household estimate'

    income_validation = tract_context.dropna(subset=[
        'official_median_household_income',
        'bracket_median_household_income',
    ]).copy()
    absolute_differences = (
        income_validation['official_median_household_income']
        - income_validation['bracket_median_household_income']
    ).abs()
    remaining_missing = tract_context['median_household_income'].isna().sum()
    validation_summary = pd.DataFrame([{
        'tracts_compared': len(income_validation),
        'median_absolute_difference': absolute_differences.median(),
        'mean_absolute_difference': absolute_differences.mean(),
        'correlation': income_validation['official_median_household_income'].corr(
            income_validation['bracket_median_household_income']
        ),
        'missing_official_values_filled': int(use_bracket_estimate.sum()),
        'remaining_missing_values': int(remaining_missing),
    }])
    official_missing = int(missing_official.sum())
    estimated_count = int(use_bracket_estimate.sum())
    print(
        f'ACS tract-year rows: {len(by_tract_year):,}; '
        f'2024 tract rows: {len(tract_context):,}; '
        f'official median incomes missing: {official_missing:,}; '
        f'estimated from income brackets: {estimated_count:,}; '
        f'still missing: {remaining_missing:,}'
    )
    return {
        'sf_acs_income_brackets_by_tract_year.csv': by_tract_year,
        'sf_tract_socioeconomic_table.csv': tract_context,
        'sf_income_bracket_median_validation.csv': validation_summary,
    }


def main():
    tract_areas = load_tract_areas()
    transit = load_checkpoints()
    if transit.empty:
        return

    if not SCHEDULE_FILE.is_file():
        rebuild_sfmta_schedule()
    schedule = pd.read_csv(SCHEDULE_FILE, dtype={'tract_geoid': 'string'})
    walk_coverage, transit_stops = build_walk_coverage(tract_areas)
    income_tables = build_income_tables()
    acs_columns = [
        'tract_geoid', 'acs_year', 'acs_period', 'population', 'population_moe',
        'median_household_income', 'median_household_income_moe',
        'poverty_universe', 'poverty_universe_moe', 'below_poverty',
        'below_poverty_moe', 'poverty_rate', 'official_median_household_income',
        'bracket_median_household_income', 'median_household_income_source',
    ]
    acs = income_tables['sf_tract_socioeconomic_table.csv'][acs_columns]
    data = build_dataset(transit, schedule, tract_areas, walk_coverage, acs)
    completed = sorted(data['year_month'].unique())
    expected = month_range(START_MONTH, END_MONTH)
    complete = len(completed) == len(expected)
    CLEANED_DIR.mkdir(parents=True, exist_ok=True)
    complete_path = CLEANED_DIR / 'sf_tract_month_transit.csv'
    partial_path = CLEANED_DIR / 'sf_tract_month_transit_partial.csv'
    output = complete_path if complete else partial_path
    old_output = partial_path if complete else complete_path
    old_output.unlink(missing_ok=True)
    data.to_csv(output, index=False)
    print(f'Saved {output.name}: {len(data):,} rows')
    if complete:
        try:
            from data_cleaning import prepare_analysis
        except ImportError:
            import prepare_analysis
        prepare_analysis.build_notebook_data(
            data, tract_areas, transit_stops, income_tables
        )
        return output
    print('Notebook tables require the complete study period.')
    return None


def map_schedule_stops_to_tracts(stops, relevant_stop_ids, tract_areas):
    selected = stops[stops['stop_id'].astype(str).isin(relevant_stop_ids)].copy()
    selected['stop_lon'] = pd.to_numeric(selected['stop_lon'], errors='coerce')
    selected['stop_lat'] = pd.to_numeric(selected['stop_lat'], errors='coerce')
    selected = selected.dropna(subset=['stop_lon', 'stop_lat'])
    points = gpd.GeoDataFrame(
        selected[['stop_id']],
        geometry=gpd.points_from_xy(selected['stop_lon'], selected['stop_lat']),
        crs='EPSG:4326',
    ).to_crs(tract_areas.crs)
    joined = gpd.sjoin(
        points,
        tract_areas[['tract_geoid', 'geometry']],
        how='inner',
        predicate='intersects',
    ).sort_values(['stop_id', 'tract_geoid']).drop_duplicates('stop_id')
    return dict(zip(joined['stop_id'].astype(str), joined['tract_geoid']))

def find_member(archive, filename):
    matches = [
        name for name in archive.namelist()
        if name.rsplit('/', 1)[-1].lower() == filename.lower()
    ]
    if not matches:
        raise FileNotFoundError(f'{filename} not found in {archive.filename}')
    if len(matches) > 1:
        raise ValueError(f'Multiple {filename} entries found in {archive.filename}')
    return matches[0]


def read_zip_csv(archive, filename, usecols=None):
    with archive.open(find_member(archive, filename)) as handle:
        return pd.read_csv(handle, dtype='string', usecols=usecols, low_memory=False)


def identify_bus_trips(routes, trips):
    required_routes = {'route_id', 'route_type'}
    required_trips = {'trip_id', 'route_id', 'service_id'}
    missing = required_routes.difference(routes.columns)
    if missing:
        raise ValueError(f'routes.txt is missing columns: {sorted(missing)}')
    missing = required_trips.difference(trips.columns)
    if missing:
        raise ValueError(f'trips.txt is missing columns: {sorted(missing)}')

    route_ids = routes['route_id'].astype('string')
    route_type = pd.to_numeric(routes['route_type'], errors='coerce')
    if 'agency_id' in routes.columns:
        agency = routes['agency_id'].fillna('').str.upper()
        sf_operator = agency.isin(SF_AGENCY_IDS) | route_ids.str.upper().str.startswith('SF:')
    else:
        sf_operator = route_ids.str.upper().str.startswith('SF:')
    bus_routes = set(route_ids.loc[sf_operator & route_type.isin(BUS_ROUTE_TYPES)].dropna())
    if not bus_routes:
        raise ValueError('No SFMTA bus routes found; inspect agency_id and route_id values')
    return trips.loc[
        trips['route_id'].isin(bus_routes), ['trip_id', 'service_id']
    ].drop_duplicates()


def service_days_by_month(calendar, calendar_dates):
    weekdays = (
        'monday', 'tuesday', 'wednesday', 'thursday',
        'friday', 'saturday', 'sunday',
    )
    regular_days = []
    if calendar is not None and not calendar.empty:
        for row in calendar.itertuples(index=False):
            service_id = str(row.service_id)
            dates = pd.date_range(
                pd.to_datetime(str(row.start_date).split('.')[0], format='%Y%m%d'),
                pd.to_datetime(str(row.end_date).split('.')[0], format='%Y%m%d'),
            )
            flags = [str(getattr(row, day)).split('.')[0] == '1' for day in weekdays]
            dates = [date for date in dates if flags[date.weekday()]]
            regular_days.extend((service_id, date) for date in dates)

    active = pd.DataFrame(regular_days, columns=['service_id', 'date'])
    if calendar_dates is not None and not calendar_dates.empty:
        exceptions = calendar_dates[['service_id', 'date', 'exception_type']].copy()
        exceptions['service_id'] = exceptions['service_id'].astype(str)
        exceptions['date'] = pd.to_datetime(
            exceptions['date'].astype(str).str.split('.').str[0],
            format='%Y%m%d',
        )
        additions = exceptions[exceptions['exception_type'].astype(str).str.startswith('1')]
        removals = exceptions[exceptions['exception_type'].astype(str).str.startswith('2')]
        active = pd.concat(
            [active, additions[['service_id', 'date']]], ignore_index=True
        ).drop_duplicates()
        if not removals.empty:
            removal_keys = pd.MultiIndex.from_frame(removals[['service_id', 'date']])
            active_keys = pd.MultiIndex.from_frame(active[['service_id', 'date']])
            active = active[~active_keys.isin(removal_keys)]

    if active.empty:
        return pd.DataFrame(columns=['service_id', 'year_month', 'active_days'])
    active['date'] = pd.to_datetime(active['date'])
    active['year_month'] = active['date'].dt.to_period('M').astype(str)
    return (
        active.groupby(['service_id', 'year_month'])
        .size()
        .reset_index(name='active_days')
    )


def stop_month_schedule(stop_time_chunks, bus_trips, service_days):
    counts = []
    for chunk in stop_time_chunks:
        selected = chunk[['trip_id', 'stop_id']].merge(
            bus_trips, on='trip_id', how='inner'
        )
        if selected.empty:
            continue
        counts.append(
            selected.groupby(['stop_id', 'service_id'])
            .size()
            .reset_index(name='daily_arrivals')
        )
    if not counts or service_days.empty:
        return pd.DataFrame(columns=['year_month', 'stop_id', 'scheduled_arrivals'])
    stop_service = (
        pd.concat(counts)
        .groupby(['stop_id', 'service_id'], as_index=False)['daily_arrivals']
        .sum()
    )
    scheduled = stop_service.merge(service_days, on='service_id', how='inner')
    scheduled = scheduled[
        scheduled['year_month'].between(STUDY_START_MONTH, STUDY_END_MONTH)
    ].copy()
    scheduled['scheduled_arrivals'] = (
        scheduled['daily_arrivals'] * scheduled['active_days']
    )
    return scheduled.groupby(
        ['year_month', 'stop_id'], as_index=False
    )['scheduled_arrivals'].sum()

def schedule_by_tract(stop_schedule, stop_to_tract):
    mapped = stop_schedule.assign(
        tract_geoid=stop_schedule['stop_id'].map(stop_to_tract)
    ).dropna(
        subset=['tract_geoid']
    )
    return (
        mapped.groupby(['year_month', 'tract_geoid'], as_index=False)
        .agg(
            bus_stop_count=('stop_id', 'nunique'),
            scheduled_arrivals=('scheduled_arrivals', 'sum'),
        )
        .sort_values(['year_month', 'tract_geoid'])
    )


def process_schedule_archive(archive_path, tract_areas, target_months):
    print(f'Processing {archive_path.name}', flush=True)
    with zipfile.ZipFile(archive_path) as archive:
        routes = read_zip_csv(archive, 'routes.txt')
        trips = read_zip_csv(archive, 'trips.txt', ['trip_id', 'route_id', 'service_id'])
        bus_trips = identify_bus_trips(routes, trips)
        service_days = service_days_by_month(
            read_zip_csv(archive, 'calendar.txt')
            if any(name.rsplit('/', 1)[-1] == 'calendar.txt' for name in archive.namelist())
            else None,
            read_zip_csv(archive, 'calendar_dates.txt')
            if any(name.rsplit('/', 1)[-1] == 'calendar_dates.txt' for name in archive.namelist())
            else None,
        )
        stop_times = pd.read_csv(
            archive.open(find_member(archive, 'stop_times.txt')),
            dtype='string',
            usecols=['trip_id', 'stop_id'],
            chunksize=CHUNK_SIZE,
        )
        stop_schedule = stop_month_schedule(stop_times, bus_trips, service_days)
        if stop_schedule.empty:
            return pd.DataFrame(
                columns=[
                    'year_month',
                    'tract_geoid',
                    'bus_stop_count',
                    'scheduled_arrivals',
                ]
            )
        relevant_stops = set(stop_schedule['stop_id'])
        stops = read_zip_csv(archive, 'stops.txt', ['stop_id', 'stop_lon', 'stop_lat'])
        stop_to_tract = map_schedule_stops_to_tracts(
            stops, relevant_stops, tract_areas
        )
        schedule = schedule_by_tract(stop_schedule, stop_to_tract)
        return schedule.loc[schedule['year_month'].isin(target_months)].copy()

def source_archive(month, source_dir):
    name = 'sfmta_2022-09.zip' if month in FALLBACK_MONTHS else f'regional_gtfs_{month}.zip'
    path = source_dir / name
    if not path.is_file():
        raise FileNotFoundError(f'Missing schedule source archive: {path}')
    if not zipfile.is_zipfile(path):
        raise ValueError(f'Invalid or incomplete separately downloaded GTFS archive: {path}')
    return path


def build_schedule(source_dir=SCHEDULE_SOURCE_DIR):
    months = month_range(STUDY_START_MONTH, STUDY_END_MONTH)
    tract_areas = load_tract_areas()
    months_by_archive = {}
    for month in months:
        archive = source_archive(month, source_dir)
        months_by_archive.setdefault(archive, set()).add(month)

    frames = []
    for archive, target_months in months_by_archive.items():
        frame = process_schedule_archive(archive, tract_areas, target_months)
        if frame.empty:
            raise RuntimeError(f'No SFMTA bus schedule rows in {archive.name}')
        frames.append(frame)
    schedule = pd.concat(frames, ignore_index=True)
    schedule = schedule.drop_duplicates(['year_month', 'tract_geoid'])
    grid = pd.MultiIndex.from_product(
        [months, sorted(tract_areas['tract_geoid'])],
        names=['year_month', 'tract_geoid']
    ).to_frame(index=False)
    output = grid.merge(schedule, on=['year_month', 'tract_geoid'], how='left')
    output['bus_stop_count'] = output['bus_stop_count'].fillna(0).astype(int)
    output['scheduled_arrivals'] = output['scheduled_arrivals'].fillna(0).astype(int)
    areas = tract_areas.set_index('tract_geoid')['area_sqmi']
    output['area_sqmi'] = output['tract_geoid'].map(areas)
    output['stops_per_sqmi'] = output['bus_stop_count'] / output['area_sqmi']
    output['scheduled_arrivals_per_stop'] = (
        output['scheduled_arrivals'] / output['bus_stop_count'].replace(0, pd.NA)
    )
    return output.sort_values(['year_month', 'tract_geoid']).reset_index(drop=True)


def rebuild_sfmta_schedule(source_dir=SCHEDULE_SOURCE_DIR, output=SCHEDULE_FILE):
    schedule = build_schedule(source_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    schedule.to_csv(output, index=False)
    print(f'Saved {output.name}: {len(schedule):,} rows')
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Build cleaned notebook data or the raw SFMTA schedule snapshot'
    )
    parser.add_argument(
        '--build-schedule', action='store_true',
        help='Rebuild the schedule CSV from archived GTFS sources',
    )
    parser.add_argument('--schedule-source-dir', type=Path, default=SCHEDULE_SOURCE_DIR)
    parser.add_argument('--schedule-output', type=Path, default=SCHEDULE_FILE)
    args = parser.parse_args()
    if args.build_schedule:
        rebuild_sfmta_schedule(args.schedule_source_dir, args.schedule_output)
    else:
        main()
