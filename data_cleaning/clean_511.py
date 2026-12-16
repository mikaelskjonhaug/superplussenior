import zipfile
from pathlib import Path

import geopandas as gpd
import pandas as pd

from data_cleaning.build_dataset import (
    CHUNK_SIZE,
    CLEANING_AUDIT_DIR,
    TRANSIT_CACHE_VERSION,
    TRACT_MONTHLY_DIR,
    get_bus_routes,
    load_tract_areas,
)


def map_stops_to_tracts(stops, tract_areas, return_audit=False):
    stops = stops.copy()
    stop_count = len(stops)
    stops['stop_lon'] = pd.to_numeric(stops['stop_lon'], errors='coerce')
    stops['stop_lat'] = pd.to_numeric(stops['stop_lat'], errors='coerce')
    stops = stops.dropna(subset=['stop_lon', 'stop_lat'])
    invalid_coordinates = stop_count - len(stops)
    points = gpd.GeoDataFrame(
        {'stop_id': stops['stop_id'].astype(str)},
        geometry=gpd.points_from_xy(stops['stop_lon'], stops['stop_lat']),
        crs='EPSG:4326',
    ).to_crs(tract_areas.crs)
    joined = gpd.sjoin(
        points,
        tract_areas[['tract_geoid', 'geometry']],
        how='inner',
        predicate='intersects',
    )
    matched_stops = joined['stop_id'].nunique()
    unmatched_stops = len(stops) - matched_stops
    joined_count = len(joined)
    joined = joined.sort_values(['stop_id', 'tract_geoid'])
    joined = joined.drop_duplicates('stop_id')
    print(
        f'511 stops retained: {len(joined):,}; invalid coordinates removed: '
        f'{invalid_coordinates:,}; unmatched stops removed: {unmatched_stops:,}; '
        f'duplicate tract matches removed: {joined_count - len(joined):,}'
    )
    mapping = dict(zip(joined['stop_id'], joined['tract_geoid']))
    audit = {
        'stops_within_bounds': stop_count,
        'invalid_stop_coordinates_removed': invalid_coordinates,
        'unmatched_stops_removed': unmatched_stops,
        'duplicate_tract_matches_removed': joined_count - len(joined),
        'stops_matched_to_tract': len(joined),
    }
    if return_audit:
        return mapping, audit
    return mapping


def time_to_seconds(values):
    text = values.astype('string').str.strip()
    seconds = pd.to_numeric(text, errors='coerce')
    seconds = seconds.where(seconds >= 0)
    time_parts = text.str.extract(r'^(\d{1,3}):([0-5]\d):([0-5]\d)$')
    time_parts = time_parts.apply(pd.to_numeric, errors='coerce')
    clock_seconds = time_parts[0] * 3600 + time_parts[1] * 60 + time_parts[2]
    return seconds.fillna(clock_seconds)


def clean_chunk(chunk, month, bus_routes, stop_to_tract, stop_column, date_column):
    audit = {'raw_observations': len(chunk)}
    selected = chunk[chunk['route_id'].isin(bus_routes)].copy()
    audit['non_muni_bus_rows_removed'] = len(chunk) - len(selected)
    if 'schedule_relationship' in selected.columns:
        excluded = ['1', '2', 'SKIPPED', 'NO_DATA', 'CANCELED']
        relationship = selected['schedule_relationship'].fillna('').str.upper()
        before = len(selected)
        selected = selected[~relationship.isin(excluded)]
        audit['invalid_relationship_rows_removed'] = before - len(selected)
    else:
        audit['invalid_relationship_rows_removed'] = 0

    keys = ['trip_id', date_column, stop_column]
    duplicate_rows = selected.duplicated(keys).sum()
    selected = selected.drop_duplicates(keys)
    audit['duplicate_rows_removed'] = int(duplicate_rows)
    selected['tract_geoid'] = selected[stop_column].map(stop_to_tract)
    before = len(selected)
    selected = selected[selected['tract_geoid'].notna()].copy()
    audit['unmatched_stop_rows_removed'] = before - len(selected)
    selected['service_month'] = (
        selected[date_column].str[:4] + '-' + selected[date_column].str[4:6]
    )
    selected['observed_seconds'] = time_to_seconds(selected['observed_arrival_time'])
    selected['scheduled_seconds'] = time_to_seconds(selected['scheduled_arrival_time'])
    valid_date = selected[date_column].str.fullmatch(r'\d{8}', na=False)
    before = len(selected)
    selected = selected[valid_date].copy()
    audit['invalid_service_date_rows_removed'] = before - len(selected)
    before = len(selected)
    selected = selected[selected['service_month'].eq(month)].copy()
    audit['outside_month_rows_removed'] = before - len(selected)
    before = len(selected)
    selected = selected[selected['observed_seconds'].notna()].copy()
    audit['missing_observed_time_rows_removed'] = before - len(selected)
    audit['retained_observations'] = len(selected)
    audit['missing_scheduled_time_retained'] = int(
        selected['scheduled_seconds'].isna().sum()
    )
    selected.attrs['cleaning_counts'] = audit
    return selected


def process_month(path, month, tract_areas):
    raw_observations = 0
    cleaned_observations = 0
    observation_audit = {}
    summaries = []
    stop_pairs = []
    day_pairs = []
    with zipfile.ZipFile(path) as archive:
        files = {Path(name).name.lower(): name for name in archive.namelist()}
        needed = ['routes.txt', 'stops.txt', 'stop_observations.txt']
        if any(name not in files for name in needed):
            print(f'{month} cleaned tract summary: 0 rows (required archive files are missing)')
            return pd.DataFrame()

        routes = pd.read_csv(archive.open(files['routes.txt']), dtype='string')
        bus_routes = get_bus_routes(routes)
        stops = pd.read_csv(
            archive.open(files['stops.txt']),
            dtype='string',
            usecols=['stop_id', 'stop_lon', 'stop_lat'],
        )
        longitude = pd.to_numeric(stops['stop_lon'], errors='coerce')
        latitude = pd.to_numeric(stops['stop_lat'], errors='coerce')
        stop_count = len(stops)
        stops = stops[
            longitude.between(-122.53, -122.34) & latitude.between(37.70, 37.84)
        ]
        print(
            f'{month} stops outside SF bounds removed: {stop_count - len(stops):,}'
        )
        stop_to_tract, stop_audit = map_stops_to_tracts(
            stops, tract_areas, return_audit=True
        )
        stop_audit['raw_stops'] = stop_count
        stop_audit['stops_outside_sf_bounds_removed'] = stop_count - len(stops)

        observations = files['stop_observations.txt']
        header = pd.read_csv(archive.open(observations), nrows=0).columns
        stop_column = 'stop_id' if 'stop_id' in header else 'to_stop_id'
        date_column = (
            'trip_start_date' if 'trip_start_date' in header else 'service_date'
        )
        columns = [
            'trip_id',
            'route_id',
            stop_column,
            date_column,
            'schedule_relationship',
            'scheduled_arrival_time',
            'observed_arrival_time',
        ]
        columns = [column for column in columns if column in header]
        chunks = pd.read_csv(
            archive.open(observations),
            dtype='string',
            usecols=columns,
            chunksize=CHUNK_SIZE,
            low_memory=False,
        )

        for chunk in chunks:
            raw_observations += len(chunk)
            selected = clean_chunk(
                chunk,
                month,
                bus_routes,
                stop_to_tract,
                stop_column,
                date_column,
            )
            for key, value in selected.attrs['cleaning_counts'].items():
                observation_audit[key] = observation_audit.get(key, 0) + value
            if selected.empty:
                continue
            cleaned_observations += len(selected)

            delay = selected['observed_seconds'] - selected['scheduled_seconds']
            delay = delay.where(delay > -43200, delay + 86400)
            delay = delay.where(delay < 43200, delay - 86400)
            selected['delay_seconds'] = delay
            selected['has_schedule'] = selected['scheduled_seconds'].notna()
            selected['on_time'] = delay.between(-60, 240)
            summaries.append(
                selected.groupby('tract_geoid', as_index=False).agg(
                    observed_arrivals=('trip_id', 'size'),
                    on_time_eligible_arrivals=('has_schedule', 'sum'),
                    on_time_arrivals=('on_time', 'sum'),
                    delay_seconds=('delay_seconds', 'sum'),
                )
            )
            stop_pairs.append(selected[['tract_geoid', stop_column]].drop_duplicates())
            day_pairs.append(selected[['tract_geoid', date_column]].drop_duplicates())

    duplicates = observation_audit['duplicate_rows_removed']
    print(
        f'{month} 511 observations retained after cleaning: '
        f'{cleaned_observations:,} of {raw_observations:,}; '
        f'duplicates removed within chunks: '
        f'{duplicates:,}'
    )
    if not summaries:
        print(f'{month} cleaned tract summary: 0 rows (no valid observations)')
        return pd.DataFrame()

    data = pd.concat(summaries).groupby('tract_geoid', as_index=False).sum()
    stop_counts = (
        pd.concat(stop_pairs)
        .drop_duplicates()
        .groupby('tract_geoid')
        .size()
        .rename('observed_stop_count')
    )
    day_counts = (
        pd.concat(day_pairs)
        .drop_duplicates()
        .groupby('tract_geoid')
        .size()
        .rename('observed_service_days')
    )
    data = data.merge(stop_counts, on='tract_geoid').merge(day_counts, on='tract_geoid')
    data['year_month'] = month
    data['cache_version'] = TRANSIT_CACHE_VERSION
    data['on_time_pct'] = (
        100 * data['on_time_arrivals'] / data['on_time_eligible_arrivals']
    )
    data['mean_delay_minutes'] = data['delay_seconds'] / (
        60 * data['on_time_eligible_arrivals']
    )
    columns = [
        'year_month',
        'tract_geoid',
        'observed_stop_count',
        'observed_service_days',
        'observed_arrivals',
        'on_time_eligible_arrivals',
        'on_time_arrivals',
        'on_time_pct',
        'mean_delay_minutes',
        'cache_version',
    ]
    data = data[columns].sort_values('tract_geoid').reset_index(drop=True)
    audit = {'year_month': month, **stop_audit, **observation_audit}
    audit['tract_summary_rows'] = len(data)
    data.attrs['cleaning_audit'] = audit
    print(f'{month} observations after summarizing by tract: {len(data):,} rows')
    return data


def clean_month(path, month):
    data = process_month(Path(path), month, load_tract_areas())
    if data.empty:
        return None
    audit = data.attrs['cleaning_audit']
    TRACT_MONTHLY_DIR.mkdir(parents=True, exist_ok=True)
    CLEANING_AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    output = TRACT_MONTHLY_DIR / f'transit_{month}.csv'
    audit_output = CLEANING_AUDIT_DIR / f'cleaning_{month}.csv'
    data.to_csv(output, index=False)
    pd.DataFrame([audit]).to_csv(audit_output, index=False)
    print(f'Saved {output.name}: {len(data):,} rows')
    return output
