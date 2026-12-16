from pathlib import Path
from datetime import datetime, timezone
import json
from urllib.request import urlopen

import geopandas as gpd
import pandas as pd
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'outputs/sidewalk_audit'


def normalize_street(names):
    return (
        names.fillna('').str.upper().str.strip()
        .str.replace(r'\s+(ST|AVE|BLVD|DR|WAY|RD|PL|TER|CT|LN)\.?\s*$', '', regex=True)
        .str.replace(r'^0+(?=\d)', '', regex=True).str.strip()
    )


def compare_inventory(saved, candidates):
    url = 'https://data.sf.gov/resource/i28k-bkz6.json?$limit=50000&$order=stopid'
    snapshot = OUTPUT / 'muni_inventory_snapshot.json'
    if not snapshot.exists():
        with urlopen(url, timeout=60) as response:
            records = json.load(response)
        assert len(records) < 50000, 'Inventory may be truncated; paginate before comparing.'
        snapshot.write_text(json.dumps({
            'source': url, 'retrieved_utc': datetime.now(timezone.utc).isoformat(),
            'records': records,
        }), encoding='utf-8')
    inventory = pd.DataFrame(json.loads(snapshot.read_text(encoding='utf-8'))['records'])
    duplicated_ids = inventory.loc[inventory['stopid'].duplicated(keep=False), 'stopid']
    unique = inventory[~inventory['stopid'].isin(duplicated_ids)]
    columns = ['stopid', 'stopname', 'onstreet', 'atstreet', 'latitude', 'longitude', 'data_as_of']
    review = saved.merge(unique[columns], left_on='stop_id', right_on='stopid',
                         how='left', validate='one_to_one')
    review['inventory_street'] = normalize_street(review['onstreet'])
    review['same_coordinates'] = (
        review['stop_lat'].round(6).eq(pd.to_numeric(review['latitude']).round(6))
        & review['stop_lon'].round(6).eq(pd.to_numeric(review['longitude']).round(6))
    )
    review['inventory_status'] = 'eligible for comparison'
    review.loc[review['inventory_street'].eq(''), 'inventory_status'] = 'missing onstreet'
    review.loc[~review['same_coordinates'], 'inventory_status'] = 'coordinates differ'
    review.loc[review['stopid'].isna(), 'inventory_status'] = 'missing inventory record'
    review.loc[review['stop_id'].isin(duplicated_ids), 'inventory_status'] = 'duplicate inventory ID'
    options = candidates.drop(columns='geometry').copy()
    options['normalized_street'] = normalize_street(options['street'])
    options['normalized_name_match'] = options['normalized_street'].eq(
        normalize_street(options['own_street']))
    normalized = options.sort_values(
        ['normalized_name_match', 'distance_m'], ascending=[False, True]
    ).drop_duplicates('stop_id').set_index('stop_id')
    baseline = options[options['candidate_rank'].eq(1)].set_index('stop_id')
    review['baseline_objectid'] = review['stop_id'].map(baseline['objectid'])
    review['baseline_street'] = review['stop_id'].map(baseline['street'])
    review['normalized_name_record'] = review['stop_id'].map(
        normalized['record_category']).fillna('unmatched')
    eligible = review[review['inventory_status'].eq('eligible for comparison')]
    agency_options = options.merge(eligible[['stop_id', 'inventory_street']], on='stop_id')
    agency_options = agency_options[
        agency_options['normalized_street'].eq(agency_options['inventory_street'])]
    nearest = agency_options.sort_values('distance_m').drop_duplicates('stop_id').set_index('stop_id')
    review['inventory_objectid'] = review['stop_id'].map(nearest['objectid'])
    review['inventory_distance_m'] = review['stop_id'].map(nearest['distance_m'])
    review['inventory_candidate_record'] = review['stop_id'].map(nearest['record_category'])
    review['inventory_category_count'] = review['stop_id'].map(
        agency_options.groupby('stop_id')['record_category'].nunique()).fillna(0).astype(int)
    review['inventory_segment_count'] = review['stop_id'].map(
        agency_options.groupby('stop_id')['cnn'].nunique()).fillna(0).astype(int)
    eligible_mask = review['inventory_status'].eq('eligible for comparison')
    review.loc[eligible_mask & review['inventory_category_count'].eq(0), 'inventory_status'] = 'no same-street candidate'
    review.loc[eligible_mask & review['inventory_category_count'].gt(1), 'inventory_status'] = 'candidate categories disagree'
    review.loc[eligible_mask & review['inventory_category_count'].eq(1), 'inventory_status'] = 'candidate categories agree'
    review['inventory_nearest_record'] = review['inventory_candidate_record'].fillna(review['sidewalk_record'])
    review['inventory_agreement_record'] = review['sidewalk_record'].where(
        ~review['inventory_category_count'].eq(1), review['inventory_candidate_record'])
    review.to_csv(OUTPUT / 'inventory_comparison.csv', index=False)
    assert len(review) == len(saved) and review['stop_id'].is_unique
    assert review.loc[review['stop_id'].eq('3927'), 'inventory_street'].item() == 'LA PLAYA'
    assert review.loc[review['stop_id'].eq('7815'), 'inventory_nearest_record'].item() == 'both sides'

    scenarios = ['sidewalk_record', 'normalized_name_record',
                 'inventory_nearest_record', 'inventory_agreement_record']
    group_rows, tract_tables = [], []
    for scenario in scenarios:
        for frequent, group in review.groupby('is_frequent'):
            group_rows.append({
                'scenario': scenario, 'is_frequent': frequent, 'stops': len(group),
                'both_sides': group[scenario].eq('both sides').sum(),
                'both_sides_pct': 100 * group[scenario].eq('both sides').mean(),
                'changed_categories': group[scenario].ne(group['sidewalk_record']).sum(),
            })
        tract = review.assign(
            both_sides=review[scenario].eq('both sides'),
            unknown=review[scenario].eq('unknown'),
        ).groupby('tract_geoid').agg(
            stops=('stop_id', 'size'), both_sides_pct=('both_sides', 'mean'),
            unknown_pct=('unknown', 'mean'))
        tract[['both_sides_pct', 'unknown_pct']] *= 100
        tract['scenario'] = scenario
        tract_tables.append(tract.reset_index())
    groups = pd.DataFrame(group_rows)
    tracts = pd.concat(tract_tables, ignore_index=True)
    groups.to_csv(OUTPUT / 'inventory_group_comparison.csv', index=False)
    tracts.to_csv(OUTPUT / 'inventory_tract_comparison.csv', index=False)
    published = pd.read_csv(ROOT / 'data/cleaned/notebook/tract_access_measures.csv',
                            dtype={'tract_geoid': 'string'})
    published = published[published['population'].ge(500)]
    correlations = []
    for scenario in scenarios:
        comparison = tracts[tracts['scenario'].eq(scenario)].merge(
            published[['tract_geoid', 'median_household_income', 'poverty_rate']],
            on='tract_geoid', validate='one_to_one')
        for measure in ['both_sides_pct', 'unknown_pct']:
            for demographic in ['median_household_income', 'poverty_rate']:
                pair = comparison[[measure, demographic]].dropna()
                correlations.append({
                    'scenario': scenario, 'measure': measure, 'compared_with': demographic,
                    'tracts': len(pair), 'spearman_rho': pair[measure].corr(pair[demographic], method='spearman'),
                })
    pd.DataFrame(correlations).to_csv(OUTPUT / 'inventory_correlation_comparison.csv', index=False)
    print('\nInventory dates:', inventory['data_as_of'].value_counts().to_dict())
    print('Inventory status:\n', review['inventory_status'].value_counts().to_string())
    switched = review['inventory_objectid'].notna() & review['inventory_objectid'].ne(review['baseline_objectid'])
    print('Nearest inventory scenario changes segment assignments:', int(switched.sum()))
    print('Scenario results (all stops retained):\n', groups.to_string(index=False))
    print('Existing tract correlations:\n', pd.DataFrame(correlations).to_string(index=False))


def plot_cases(case_ids, stops, streets, candidates, filename):
    fig, axes = plt.subplots(len(case_ids), 1, figsize=(9, 5 * len(case_ids)))
    for ax, stop_id in zip(axes, case_ids):
        stop = stops[stops['stop_id'].eq(stop_id)].iloc[0]
        point = stop.geometry
        options = candidates[candidates['stop_id'].eq(stop_id)]
        for row in options.itertuples():
            line = streets.geometry.loc[row.index_right]
            x, y = line.xy
            selected = row.candidate_rank == 1
            ax.plot(
                [value - point.x for value in x], [value - point.y for value in y],
                color='tab:red' if selected else 'grey',
                linewidth=3 if selected else 1,
                label=f'{row.candidate_rank}: {row.street}, {row.distance_m:.1f} m, {row.record_category}',
            )
        ax.scatter([0], [0], marker='*', s=120, color='black', zorder=5, label='GTFS stop')
        ax.set_title(f'{stop_id}: {stop.stop_name}')
        ax.set_xlabel('East-west offset from stop (meters)')
        ax.set_ylabel('North-south offset (meters)')
        ax.set_xlim(-75, 75)
        ax.set_ylim(-75, 75)
        ax.set_aspect('equal')
        ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=8)
    fig.suptitle('Geometry inspection: red = current selection; not verified sidewalk access', fontsize=11)
    fig.text(.02, .005, 'Sources: saved fall 2026 GTFS stops and DataSF 2014 sidewalk attributes on street centerlines. EPSG:7131.')
    fig.tight_layout(rect=(0, .02, 1, .98))
    fig.savefig(OUTPUT / filename, dpi=130, bbox_inches='tight')
    plt.close(fig)


def main():
    saved = pd.read_csv(
        ROOT / 'data/cleaned/notebook/stop_sidewalk_matches.csv',
        dtype={'stop_id': 'string', 'tract_geoid': 'string'},
    )
    saved['is_frequent'] = saved['is_15_minute_service']
    stops = gpd.GeoDataFrame(
        saved.copy(),
        geometry=gpd.points_from_xy(saved['stop_lon'], saved['stop_lat']),
        crs='EPSG:4326',
    ).to_crs('EPSG:7131')
    streets = gpd.read_file(ROOT / 'data/raw/sf_sidewalk_widths_2014.geojson')
    streets = streets.to_crs(stops.crs)
    stops['own_street'] = (
        stops['stop_name'].str.split('&').str[0].str.upper()
        .str.replace(r'\s+(ST|AVE|BLVD|DR|WAY|RD|PL|TER|CT|LN)\.?\s*$', '', regex=True)
        .str.strip()
    )
    streets['street'] = streets['street'].fillna('').str.upper()
    width = pd.to_numeric(streets['sidewalk_f'], errors='coerce').fillna(0)
    side = streets['side'].fillna('').str.upper()
    streets['record_category'] = 'unknown'
    streets.loc[(width != 0) & side.eq('BOTH'), 'record_category'] = 'both sides'
    streets.loc[(width != 0) & ~side.isin(['BOTH', '']), 'record_category'] = 'side-specific record'

    candidates = gpd.sjoin(
        stops,
        streets[['objectid', 'cnn', 'street', 'side', 'sidewalk_f', 'record_category', 'geometry']],
        predicate='dwithin', distance=50,
    )
    lines = streets.geometry.loc[candidates['index_right']].set_axis(candidates.index)
    candidates['distance_m'] = candidates.geometry.distance(lines)
    candidates['same_street'] = candidates['own_street'].eq(candidates['street'])
    candidates = candidates.sort_values(['same_street', 'distance_m'], ascending=[False, True])
    candidates['candidate_rank'] = candidates.groupby('stop_id').cumcount() + 1
    best = candidates[candidates['candidate_rank'].eq(1)]
    assert (best['distance_m'] - best['sidewalk_match_distance_m']).abs().max() < 1e-6
    assert best['record_category'].eq(best['sidewalk_record']).all()

    OUTPUT.mkdir(parents=True, exist_ok=True)
    columns = [
        'stop_id', 'stop_name', 'own_street', 'objectid', 'cnn', 'street',
        'side', 'sidewalk_f', 'record_category', 'distance_m', 'same_street',
        'candidate_rank',
    ]
    candidates[columns].to_csv(OUTPUT / 'candidates.csv', index=False)
    compare_inventory(saved, candidates)

    distant_ids = ['3927', '7916', '4829', '7815']
    mismatch_ids = best[~best['same_street']].sort_values('stop_id')['stop_id'].head(3).tolist()
    ordinary_ids = best[best['same_street']].sort_values('stop_id')['stop_id'].head(3).tolist()
    unmatched_ids = saved[saved['sidewalk_record'].eq('unmatched')]['stop_id'].tolist()
    case_ids = list(dict.fromkeys(distant_ids + mismatch_ids + ordinary_ids + unmatched_ids))
    cases = saved[saved['stop_id'].isin(case_ids)].copy()
    cases.to_csv(OUTPUT / 'review_stops.csv', index=False)
    plot_cases(distant_ids, stops, streets, candidates, 'distant_cases.png')
    plot_cases(mismatch_ids + ordinary_ids, stops, streets, candidates, 'comparison_cases.png')
    for stop_id in case_ids:
        stop = saved[saved['stop_id'].eq(stop_id)].iloc[0]
        print('\n', stop_id, stop['stop_name'], stop['stop_lat'], stop['stop_lon'])
        print(candidates.loc[candidates['stop_id'].eq(stop_id), columns].to_string(index=False))

    conflicts = candidates.groupby(['stop_id', 'cnn'])['record_category'].nunique()
    print('\nStop/CNN pairs with different record categories:', int(conflicts.gt(1).sum()))
    numeric_name_match = (
        best['own_street'].str.replace(r'^0+(?=\d)', '', regex=True)
        .eq(best['street'].str.replace(r'^0+(?=\d)', '', regex=True))
    )
    print('Name mismatches explained by leading zeros:', int((numeric_name_match & ~best['same_street']).sum()))
    print('Reproduced matched stops:', len(best), 'out of', len(saved))
    print('Saved audit tables to', OUTPUT)


if __name__ == '__main__':
    main()
