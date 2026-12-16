import urllib.request

import geopandas as gpd
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import spearmanr

try:
    from data_cleaning import build_dataset
except ImportError:
    import build_dataset

GTFS_DIR = build_dataset.GTFS_DIR
OUTPUT_DIR = build_dataset.NOTEBOOK_DIR
FIGURE_DIR = build_dataset.ROOT / 'outputs' / 'visualizations'
SIDEWALK_FILE = build_dataset.RAW_DIR / 'sf_sidewalk_widths_2014.geojson'
SIDEWALK_URL = 'https://data.sf.gov/resource/4g86-grxu.geojson?$limit=50000'

CRS = 'EPSG:7131'
WEEKDAY_SCHEDULES = sorted(build_dataset.WEEKDAY_SERVICE_IDS)
TEN_MINUTE_BUSES_PER_HOUR = build_dataset.TEN_MINUTE_BUSES_PER_HOUR
FIFTEEN_MINUTE_BUSES_PER_HOUR = build_dataset.FIFTEEN_MINUTE_BUSES_PER_HOUR


def buses_per_hour_at_each_stop():
    routes = pd.read_csv(GTFS_DIR / 'routes.txt', dtype='string')
    trips = pd.read_csv(GTFS_DIR / 'trips.txt', dtype='string')
    bus_trips = trips[trips['route_id'].isin(build_dataset.get_bus_routes(routes))]
    weekday_trips = set(bus_trips.loc[bus_trips['service_id'].isin(WEEKDAY_SCHEDULES), 'trip_id'])

    stop_times = pd.read_csv(GTFS_DIR / 'stop_times.txt', dtype='string',
                             usecols=['trip_id', 'arrival_time', 'stop_id'])
    stop_times = stop_times[stop_times['trip_id'].isin(set(bus_trips['trip_id']))]
    all_bus_stops = stop_times['stop_id'].unique()

    weekday = stop_times[stop_times['trip_id'].isin(weekday_trips)].dropna(subset=['arrival_time'])
    hour = weekday['arrival_time'].str.split(':').str[0].astype(int)
    peak = weekday[hour.isin([7, 8])]

    buses = peak.groupby('stop_id').size() / (len(WEEKDAY_SCHEDULES) * 2)
    stops = pd.DataFrame({'stop_id': all_bus_stops})
    stops['buses_per_hour'] = stops['stop_id'].map(buses).fillna(0)
    stops['is_10_minute_service'] = (
        stops['buses_per_hour'] >= TEN_MINUTE_BUSES_PER_HOUR
    )
    stops['is_15_minute_service'] = (
        stops['buses_per_hour'] >= FIFTEEN_MINUTE_BUSES_PER_HOUR
    )
    ten_minute_count = stops['is_10_minute_service'].sum()
    fifteen_minute_count = stops['is_15_minute_service'].sum()
    print(
        f'Bus stops: {len(stops):,}; 10-minute service: {ten_minute_count:,}; '
        f'15-minute service: {fifteen_minute_count:,}'
    )
    return stops


def add_locations_and_tracts(stops):
    reference_stop_count = len(stops)
    locations = pd.read_csv(GTFS_DIR / 'stops.txt', dtype='string',
                            usecols=['stop_id', 'stop_name', 'stop_lat', 'stop_lon'])
    stops = stops.merge(locations, on='stop_id')
    stops = gpd.GeoDataFrame(
        stops, crs='EPSG:4326',
        geometry=gpd.points_from_xy(
            stops['stop_lon'].astype(float),
            stops['stop_lat'].astype(float),
        ),
    ).to_crs(CRS)
    tracts = build_dataset.load_tract_areas().to_crs(CRS)
    stops = gpd.sjoin(stops, tracts[['tract_geoid', 'geometry']], how='inner', predicate='within')
    print(
        f'Stops inside a census tract: {len(stops):,} of '
        f'{reference_stop_count:,}; outside tract boundaries: '
        f'{reference_stop_count - len(stops):,}'
    )
    return stops.drop(columns='index_right'), tracts


def add_sidewalks(stops):
    if not SIDEWALK_FILE.is_file():
        urllib.request.urlretrieve(SIDEWALK_URL, SIDEWALK_FILE)
    streets = gpd.read_file(SIDEWALK_FILE).to_crs(CRS)
    width = pd.to_numeric(streets['sidewalk_f'], errors='coerce').fillna(0)
    side = streets['side'].fillna('').str.upper()
    streets['sidewalk_record'] = 'unknown'
    streets.loc[
        (width != 0) & (side == 'BOTH'), 'sidewalk_record'
    ] = 'both sides'
    streets.loc[
        (width != 0) & ~side.isin(['BOTH', '']), 'sidewalk_record'
    ] = 'side-specific record'
    streets['street'] = streets['street'].fillna('').str.upper()

    stop_names = stops['stop_name'].str.split('&').str[0].str.upper()
    stops['own_street'] = stop_names.str.replace(
        r'\s+(ST|AVE|BLVD|DR|WAY|RD|PL|TER|CT|LN)\.?\s*$',
        '',
        regex=True,
    ).str.strip()
    nearby = gpd.sjoin(
        stops[['stop_id', 'own_street', 'geometry']],
        streets[['street', 'sidewalk_record', 'geometry']],
        predicate='dwithin',
        distance=50,
    )
    nearby_streets = streets.geometry.loc[nearby['index_right']]
    nearby_streets = nearby_streets.set_axis(nearby.index)
    nearby['distance'] = nearby.geometry.distance(nearby_streets)
    nearby['same_street'] = nearby['own_street'] == nearby['street']
    best = nearby.sort_values(
        ['same_street', 'distance'],
        ascending=[False, True],
    ).drop_duplicates('stop_id')

    best = best.rename(columns={
        'distance': 'sidewalk_match_distance_m',
        'same_street': 'sidewalk_street_match',
    })
    match_columns = [
        'stop_id', 'sidewalk_record', 'sidewalk_match_distance_m',
        'sidewalk_street_match',
    ]
    stops = stops.merge(best[match_columns], on='stop_id', how='left')
    stops['sidewalk_record'] = stops['sidewalk_record'].fillna('unmatched')
    matched = stops['sidewalk_match_distance_m'].notna()
    same_street_pct = 100 * stops.loc[matched, 'sidewalk_street_match'].mean()
    unknown = (stops['sidewalk_record'] == 'unknown').sum()
    print(
        f'Sidewalk matches: {matched.sum():,}/{len(stops):,}; '
        f'same-street: {same_street_pct:.1f}%; unknown records: {unknown:,}'
    )
    return stops


def summarize_by_tract(stops):
    stops['known'] = stops['sidewalk_record'].isin([
        'both sides', 'side-specific record'
    ])
    stops['both_sides'] = stops['sidewalk_record'] == 'both sides'
    stops['unknown_sidewalk'] = stops['sidewalk_record'] == 'unknown'
    stops['unmatched_sidewalk'] = stops['sidewalk_record'] == 'unmatched'
    tracts = stops.groupby('tract_geoid').agg(
        stops=('stop_id', 'size'),
        ten_minute_stops=('is_10_minute_service', 'sum'),
        fifteen_minute_stops=('is_15_minute_service', 'sum'),
        total_buses_per_hour=('buses_per_hour', 'sum'),
        stops_known_sidewalk=('known', 'sum'),
        stops_sidewalk_both_sides=('both_sides', 'sum'),
        stops_sidewalk_unknown=('unknown_sidewalk', 'sum'),
        stops_sidewalk_unmatched=('unmatched_sidewalk', 'sum'),
        stops_same_street_match=('sidewalk_street_match', 'sum'),
        median_sidewalk_match_distance_m=('sidewalk_match_distance_m', 'median'),
    ).reset_index()

    acs = pd.read_csv(build_dataset.ACS_FILE, dtype={'tract_geoid': 'string'})
    acs_columns = [
        'tract_geoid',
        'population',
        'median_household_income',
        'poverty_rate',
    ]
    tracts = tracts.merge(acs[acs_columns], on='tract_geoid')
    tracts = build_dataset.add_tract_flags(tracts)
    population = tracts['population'].where(tracts['population'].gt(0))
    per_1000 = 1000 / population

    tracts['stops_per_1000'] = tracts['stops'] * per_1000
    tracts['buses_per_hour_per_stop'] = (
        tracts['total_buses_per_hour'] / tracts['stops']
    )
    tracts['buses_per_hour_per_1000'] = (
        tracts['total_buses_per_hour'] * per_1000
    )
    tracts['ten_minute_stops_per_1000'] = (
        tracts['ten_minute_stops'] * per_1000
    )
    tracts['fifteen_minute_stops_per_1000'] = (
        tracts['fifteen_minute_stops'] * per_1000
    )
    tracts['pct_sidewalk_unknown'] = (
        100 * tracts['stops_sidewalk_unknown'] / tracts['stops']
    )
    tracts['pct_sidewalk_unmatched'] = (
        100 * tracts['stops_sidewalk_unmatched'] / tracts['stops']
    )
    tracts['pct_stops_sidewalk_both_sides'] = (
        100 * tracts['stops_sidewalk_both_sides']
        / tracts['stops']
    )
    tracts['pct_sidewalk_same_street_match'] = (
        100 * tracts['stops_same_street_match'] / tracts['stops']
    )
    print(f'Tracts with a reference bus stop: {len(tracts):,}; '
          f'eligible for per-resident rates: {population.notna().sum():,}')
    return tracts


def compare_with_income(tracts):
    rows = []
    for measure in ['stops_per_1000', 'buses_per_hour_per_stop', 'buses_per_hour_per_1000',
                    'ten_minute_stops_per_1000', 'fifteen_minute_stops_per_1000',
                    'pct_stops_sidewalk_both_sides',
                    'pct_sidewalk_unknown']:
        for group in ['median_household_income', 'poverty_rate']:
            pair = tracts[[measure, group]].dropna()
            rho, p_value = spearmanr(pair[measure], pair[group])
            rows.append({'measure': measure, 'compared_with': group, 'spearman_rho': round(rho, 3),
                         'p_value': round(p_value, 4), 'tracts': len(pair)})
    return pd.DataFrame(rows)


def chart_access_and_quality(tracts):
    panels = [
        (
            'stops_per_1000', 'buses_per_hour_per_stop',
            'Bus stops per 1,000 residents',
            'Scheduled buses per hour at each stop',
            'Stop quantity and frequency are different',
        ),
        (
            'quarter_mile_10_minute_service_population_coverage_pct_2026',
            'buses_per_hour_per_stop',
            'Estimated population within 1/4 mile of 10-minute service (%)',
            'Scheduled buses per hour at each stop',
            'Coverage rises with frequency, but not perfectly',
        ),
        (
            'quarter_mile_10_minute_service_population_coverage_pct_2026',
            'on_time_pct',
            'Estimated population within 1/4 mile of 10-minute service (%)',
            'Arrivals within the schedule window (%)',
            'Access coverage does not predict adherence',
        ),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (x, y, x_label, y_label, title) in zip(axes, panels):
        columns = [x, y, 'special_land_use', 'water_only']
        pair = tracts[columns].dropna(subset=[x, y])
        if x == 'stops_per_1000':
            pair = pair[~pair['special_land_use'] & ~pair['water_only']]
        rho, _ = spearmanr(pair[x], pair[y])
        ax.scatter(
            pair[x], pair[y], s=25, alpha=.65,
            color='#2B8CBE', edgecolor='white', linewidth=.4,
        )
        ax.text(
            .03, .96, f'Spearman ρ = {rho:.2f}; n = {len(pair)}', transform=ax.transAxes,
            ha='left', va='top', fontsize=9,
        )
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.set_title(title, loc='left', fontsize=11)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_xlim(left=0)
    axes[0].set_ylim(bottom=0)
    axes[1].set_xlim(0, 100)
    axes[1].set_ylim(bottom=0)
    axes[2].set_xlim(0, 100)
    axes[2].set_ylim(0, 100)
    fig.suptitle(
        'Transit access and schedule adherence capture different tract conditions',
        x=.01, ha='left', fontsize=14,
    )
    figure_note = (
        'Each point is a tract with a reference stop and both plotted measures. '
        'The per-resident panel excludes five Census special-use tracts.\n'
        'Population coverage places each 2020 Census block population at its internal point.\n'
        'Frequency uses the fall 2026 weekday 7-9 AM schedule; adherence combines '
        'quality-passing months from March 2022 to September 2026. Sources: SFMTA GTFS; 511 SF Bay.'
    )
    fig.text(.01, -.08, figure_note, fontsize=8)
    fig.tight_layout()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        FIGURE_DIR / 'access_and_quality_relationships.png',
        dpi=200, bbox_inches='tight',
    )
    plt.close(fig)


def chart_sidewalk_by_frequency(stops):
    stops = stops.copy()
    stops['service_group'] = stops['is_10_minute_service'].map({
        False: 'Other bus stops',
        True: '10-minute-service stops\n(6+ scheduled buses per hour)',
    })
    groups = [
        'Other bus stops',
        '10-minute-service stops\n(6+ scheduled buses per hour)',
    ]
    records = ['both sides', 'side-specific record', 'unknown', 'unmatched']
    shares = 100 * pd.crosstab(
        stops['service_group'], stops['sidewalk_record'], normalize='index'
    ).reindex(index=groups, columns=records, fill_value=0)
    colors = ['#009E73', '#E69F00', '#999999', '#222222']
    labels = ['Both sides recorded', 'Side-specific record', 'Unknown', 'Unmatched']

    fig, ax = plt.subplots(figsize=(9, 4.5))
    left = pd.Series(0.0, index=groups)
    for record, color, label in zip(records, colors, labels):
        values = shares[record]
        bars = ax.barh(groups, values, left=left, color=color, label=label)
        for bar, value in zip(bars, values):
            if value >= 4:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_y() + bar.get_height() / 2,
                    f'{value:.1f}%', ha='center', va='center', fontsize=9,
                    color='white' if record != 'side-specific record' else 'black',
                )
        left += values
    ax.set_xlim(0, 100)
    ax.set_xlabel('Share of stops (%)')
    ax.set_ylabel('')
    ax.set_title(
        'Recorded sidewalk context at 10-minute-service and other Muni stops',
        loc='left',
    )
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.legend(title='Nearest 2014 sidewalk record', frameon=False, ncol=2,
              loc='upper center', bbox_to_anchor=(0.5, -0.2))
    figure_note = (
        '10-minute service means at least six scheduled weekday buses per hour from 7-9 AM. '
        'Unknown is not treated as no sidewalk.\n'
        'Sources: DataSF sidewalk widths (2014); SFMTA GTFS fall 2026.'
    )
    fig.text(0.01, -0.09, figure_note, fontsize=8)
    fig.tight_layout()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        FIGURE_DIR / 'sidewalk_records_by_service_frequency.png',
        dpi=200, bbox_inches='tight',
    )
    plt.close(fig)


def schedule_2022_vs_2026():
    history = pd.read_csv(build_dataset.SCHEDULE_FILE, dtype={'tract_geoid': 'string'})
    early_months = history['year_month'].between('2022-09', '2022-12')
    late_months = history['year_month'].between('2026-01', '2026-09')
    early = history[early_months].groupby('tract_geoid')[
        'scheduled_arrivals'
    ].sum()
    late = history[late_months].groupby('tract_geoid')[
        'scheduled_arrivals'
    ].sum()
    both = pd.concat([early, late], axis=1, keys=['2022', '2026'])
    both = both.query('`2022` > 0 and `2026` > 0')
    rho, _ = spearmanr(both['2022'], both['2026'])
    print(f'Scheduled buses by tract, 2022 vs 2026: Spearman rho = {rho:.2f} ({len(both)} tracts)')


def main():
    schedule_2022_vs_2026()
    stops = buses_per_hour_at_each_stop()
    stops, _ = add_locations_and_tracts(stops)
    stops = add_sidewalks(stops)
    tracts = summarize_by_tract(stops)
    results = compare_with_income(tracts)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stop_columns = [
        'stop_id', 'stop_name', 'stop_lat', 'stop_lon', 'tract_geoid',
        'buses_per_hour', 'is_10_minute_service', 'is_15_minute_service',
        'sidewalk_record',
        'sidewalk_match_distance_m', 'sidewalk_street_match',
    ]
    stops[stop_columns].to_csv(OUTPUT_DIR / 'stop_sidewalk_matches.csv', index=False)
    tracts.to_csv(OUTPUT_DIR / 'tract_access_measures.csv', index=False)
    results.to_csv(OUTPUT_DIR / 'access_measure_correlations.csv', index=False)
    quality = pd.read_csv(
        OUTPUT_DIR / 'tract_service_summary.csv',
        dtype={'tract_geoid': 'string'},
        usecols=[
            'tract_geoid',
            'quarter_mile_10_minute_service_population_coverage_pct_2026',
            'on_time_pct',
        ],
    )
    chart_access_and_quality(tracts.merge(quality, on='tract_geoid'))
    chart_sidewalk_by_frequency(stops)
    print(results.to_string(index=False))


if __name__ == '__main__':
    main()
