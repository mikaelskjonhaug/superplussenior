import geopandas as gpd
import pandas as pd

from data_cleaning.build_dataset import (
    ACS_BRACKET_DIR,
    BLOCK_GROUP_BOUNDARY_FILE,
    CHUNK_SIZE,
    GTFS_DIR,
    get_bus_routes,
)


def main():
    boundaries = gpd.read_file(f'zip://{BLOCK_GROUP_BOUNDARY_FILE}')
    boundaries = boundaries[boundaries['COUNTYFP'] == '075'].copy()
    boundaries['tract_geoid'] = boundaries['GEOID'].str[:11]

    routes = pd.read_csv(GTFS_DIR / 'routes.txt', dtype='string')
    trips = pd.read_csv(GTFS_DIR / 'trips.txt', dtype='string')
    bus_routes = get_bus_routes(routes)
    bus_trips = set(trips.loc[trips['route_id'].isin(bus_routes), 'trip_id'])
    bus_stops = set()
    for chunk in pd.read_csv(
        GTFS_DIR / 'stop_times.txt',
        usecols=['trip_id', 'stop_id'],
        dtype='string',
        chunksize=CHUNK_SIZE,
    ):
        bus_stops.update(chunk.loc[chunk['trip_id'].isin(bus_trips), 'stop_id'].dropna())

    stops = pd.read_csv(GTFS_DIR / 'stops.txt', dtype='string')
    stops = stops[stops['stop_id'].isin(bus_stops)].copy()
    stops['stop_lon'] = pd.to_numeric(stops['stop_lon'], errors='coerce')
    stops['stop_lat'] = pd.to_numeric(stops['stop_lat'], errors='coerce')
    stops = stops.dropna(subset=['stop_lon', 'stop_lat'])
    stop_points = gpd.GeoDataFrame(
        stops[['stop_id']],
        geometry=gpd.points_from_xy(stops['stop_lon'], stops['stop_lat']),
        crs='EPSG:4326',
    ).to_crs(boundaries.crs)
    matched = gpd.sjoin(
        stop_points,
        boundaries[['GEOID', 'tract_geoid', 'geometry']],
        how='inner',
        predicate='within',
    ).drop_duplicates('stop_id')

    block_group_counts = matched.groupby('GEOID').size().reindex(boundaries['GEOID'], fill_value=0)
    tract_counts = matched.groupby('tract_geoid').size()
    all_tracts = boundaries['tract_geoid'].drop_duplicates()
    tract_counts = tract_counts.reindex(all_tracts, fill_value=0)

    income_tables = []
    for file in sorted(ACS_BRACKET_DIR.glob('*.parquet')):
        table = pd.read_parquet(
            file,
            columns=['GEOID', 'YEAR_END', 'HH_INCOME_TOTAL', 'HH_INCOME_TOTAL_MOE'],
            filters=[('STATE_FIPS', '==', '06'), ('COUNTY_FIPS', '==', '075')],
        )
        income_tables.append(table)
    income = pd.concat(income_tables, ignore_index=True)
    income = income[pd.to_numeric(income['YEAR_END'], errors='coerce') == 2024].copy()
    estimate = pd.to_numeric(income['HH_INCOME_TOTAL'], errors='coerce')
    margin = pd.to_numeric(income['HH_INCOME_TOTAL_MOE'], errors='coerce')
    relative_margin = margin / estimate.replace(0, pd.NA)

    print(f'2024 San Francisco block groups: {len(boundaries):,}')
    tract_count = boundaries['tract_geoid'].nunique()
    print(f'2024 San Francisco census tracts: {tract_count:,}')
    print(f'Block groups with no reference stop: {(block_group_counts == 0).sum():,}')
    print(f'Median reference stops per block group: {block_group_counts.median():.1f}')
    print(f'Tracts with no reference stop: {(tract_counts == 0).sum():,}')
    print(f'Median reference stops per tract: {tract_counts.median():.1f}')
    high_margin_count = (relative_margin > 0.30).sum()
    print(f'Block groups with household-total relative MOE above 30%: {high_margin_count:,}')


if __name__ == '__main__':
    main()
