import shutil
from pathlib import Path

import folium
import geopandas as gpd
import pandas as pd
from branca.colormap import LinearColormap
from folium.plugins import TimestampedGeoJson
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'data/cleaned/notebook'
MONTHLY_FILE = ROOT / 'data/cleaned/sf_tract_month_transit.csv'
MAP_DIR = ROOT / 'docs/maps'
FIGURE_DIR = ROOT / 'docs/figures'
SITE_FIGURES = [
    ROOT / 'outputs/visualizations/access_and_quality_relationships.png',
    ROOT / 'outputs/visualizations/sidewalk_records_by_service_frequency.png',
]
SF_VIEW = box(-122.53, 37.70, -122.34, 37.84)


def add_text(map_object, title, subtitle, source):
    header = f'''
    <div style="position: fixed; top: 12px; left: 55px; z-index: 9999;
    background: white; padding: 10px 14px; border: 1px solid #777;
    border-radius: 4px; max-width: 380px; font-family: Arial;">
    <div style="font-size: 16px; font-weight: bold;">{title}</div>
    <div style="font-size: 12px; margin-top: 4px;">{subtitle}</div>
    </div>
    '''
    footer = f'''
    <div style="position: fixed; bottom: 22px; right: 8px; z-index: 9999;
    background: rgba(255,255,255,0.92); padding: 5px 8px; border-radius: 3px;
    max-width: 45%; font: 11px Arial;">{source}</div>
    '''
    style = '''
    <style>
    .legend.leaflet-control {
        background: rgba(255,255,255,0.94);
        border: 1px solid #777;
        border-radius: 4px;
        padding: 4px 7px;
    }
    @media (max-width: 900px) {
        .leaflet-top.leaflet-right { top: 170px; }
    }
    </style>
    '''
    map_object.get_root().html.add_child(folium.Element(header))
    map_object.get_root().html.add_child(folium.Element(footer))
    map_object.get_root().html.add_child(folium.Element(style))


def tract_label(geoid):
    return f'{int(str(geoid)[-6:]) / 100:.2f}'


def annual_schedule_adherence(monthly):
    quality = monthly[monthly['data_quality_pass']].copy()
    quality['year'] = quality['year_month'].str[:4]
    annual = quality.groupby(['tract_geoid', 'year'], as_index=False).agg(
        on_time_arrivals=('on_time_arrivals', 'sum'),
        eligible_arrivals=('on_time_eligible_arrivals', 'sum'),
        months=('year_month', 'nunique'),
    )
    annual['schedule_adherence'] = (
        100 * annual['on_time_arrivals'] / annual['eligible_arrivals']
    )
    return annual


def make_access_map():
    coverage_column = (
        'quarter_mile_10_minute_service_population_coverage_pct_2026'
    )
    tracts = gpd.read_parquet(DATA_DIR / 'service_tract_map.parquet').to_crs('EPSG:4326')
    stops = pd.read_csv(
        DATA_DIR / 'stop_sidewalk_matches.csv', dtype={'tract_geoid': 'string'}
    )
    tracts['geometry'] = tracts.geometry.intersection(SF_VIEW)
    tracts = tracts[~tracts.geometry.is_empty].copy()
    tracts['tract'] = tracts['tract_geoid'].map(tract_label)
    tracts['poverty_display'] = tracts['poverty_rate'].map(
        lambda value: 'Not available' if pd.isna(value) else f'{value:.1f}%'
    )
    tracts['income_display'] = tracts['median_household_income'].map(
        lambda value: 'Not available' if pd.isna(value) else f'${value:,.0f}'
    )
    tracts['coverage_display'] = tracts[coverage_column].map(
        lambda value: 'Not available' if pd.isna(value) else f'{value:.1f}%'
    )

    map_object = folium.Map(
        location=[37.76, -122.44], zoom_start=13,
        tiles='OpenStreetMap', control_scale=True,
    )
    colors = LinearColormap(
        ['#f7fcf0', '#ccebc5', '#7bccc4', '#2b8cbe', '#084081'],
        vmin=0,
        vmax=100,
        caption='Estimated population within 1/4 mile of 10-minute service (%)',
    )
    details = tracts[[
        'tract', 'poverty_display', 'income_display', 'coverage_display',
        coverage_column, 'geometry',
    ]]
    folium.GeoJson(
        details,
        name='10-minute-service walk coverage',
        style_function=lambda feature: {
            'fillColor': (
                '#bdbdbd'
                if feature['properties'][coverage_column] is None
                else colors(feature['properties'][coverage_column])
            ),
            'fillOpacity': .78,
            'color': '#333333',
            'weight': .35,
        },
        highlight_function=lambda feature: {
            'fillOpacity': .15,
            'color': '#111111',
            'weight': 2,
        },
        tooltip=folium.GeoJsonTooltip(
            fields=['tract', 'poverty_display', 'income_display', 'coverage_display'],
            aliases=[
                'Census tract:', 'Poverty rate:', 'Median household income:',
                'Estimated population within 1/4 mile of 10-minute service:',
            ],
            sticky=False,
        ),
    ).add_to(map_object)
    colors.add_to(map_object)

    sidewalk_layers = {
        'both sides': ('Both sides recorded', '#00E5FF'),
        'side-specific record': ('Side-specific record', '#FFB000'),
        'unknown': ('Sidewalk record unknown', '#F2F2F2'),
        'unmatched': ('No sidewalk segment matched', '#111111'),
    }
    layers = {
        record: folium.FeatureGroup(name=label, show=True)
        for record, (label, color) in sidewalk_layers.items()
    }
    ten_minute_stops = stops[stops['is_10_minute_service']]
    for stop in ten_minute_stops.itertuples():
        record = stop.sidewalk_record
        label, color = sidewalk_layers[record]
        popup = (
            f'{stop.stop_name}<br>'
            f'{stop.buses_per_hour:.1f} scheduled buses per hour, 7–9 AM<br>'
            f'Nearest sidewalk record: {label}'
        )
        folium.CircleMarker(
            [stop.stop_lat, stop.stop_lon], radius=3,
            color='#222222', weight=.8, fill=True,
            fill_color=color, fill_opacity=.95, popup=popup,
        ).add_to(layers[record])
    for layer in layers.values():
        layer.add_to(map_object)
    folium.LayerControl(collapsed=False).add_to(map_object)
    add_text(
        map_object,
        '10-minute Muni access and recorded sidewalk context',
        'Tract color estimates the share of residents within a quarter mile of stops '
        'with at least six scheduled buses per hour. Dots show those stops, colored '
        'by their nearest 2014 sidewalk record. '
        'Hover over a tract for context.',
        'Sources: SFMTA GTFS fall 2026; 2020 Census blocks; '
        'DataSF sidewalk widths 2014; 2024 ACS 5-year estimates.',
    )
    MAP_DIR.mkdir(parents=True, exist_ok=True)
    output = MAP_DIR / 'transit_access.html'
    map_object.save(output)
    return output


def make_reliability_map():
    monthly = pd.read_csv(MONTHLY_FILE, dtype={'tract_geoid': 'string'})
    annual = annual_schedule_adherence(monthly)

    tracts = gpd.read_parquet(DATA_DIR / 'service_tract_map.parquet')
    tracts = tracts[['tract_geoid', 'geometry']].to_crs('EPSG:4326')
    tracts['geometry'] = tracts.geometry.intersection(SF_VIEW)
    tracts = tracts[~tracts.geometry.is_empty].copy()
    tracts['geometry'] = tracts.geometry.simplify(.00015, preserve_topology=True)
    annual = tracts.merge(annual, on='tract_geoid', how='inner')
    colors = LinearColormap(
        ['#6a51a3', '#2b8cbe', '#7bccc4', '#bae4bc', '#ffffcc'],
        vmin=25,
        vmax=80,
        caption='Arrivals from 1 minute early through 4 minutes late (%)',
    )

    features = []
    for row in annual.itertuples():
        value = row.schedule_adherence
        features.append({
            'type': 'Feature',
            'geometry': row.geometry.__geo_interface__,
            'properties': {
                'time': f'{row.year}-07-01T12:00:00Z',
                'style': {
                    'color': '#555555',
                    'weight': .45,
                    'fillColor': colors(value),
                    'fillOpacity': .78,
                },
                'popup': (
                    f'Tract {tract_label(row.tract_geoid)}<br>'
                    f'{row.year} schedule adherence: {value:.1f}%<br>'
                    f'Quality-passing months: {row.months}'
                ),
            },
        })

    map_object = folium.Map(
        location=[37.76, -122.44], zoom_start=13,
        tiles='OpenStreetMap', control_scale=True,
    )
    TimestampedGeoJson(
        {'type': 'FeatureCollection', 'features': features},
        period='P1Y',
        duration='P1Y',
        add_last_point=False,
        auto_play=False,
        loop=False,
        max_speed=1,
        date_options='YYYY',
        time_slider_drag_update=True,
    ).add_to(map_object)
    colors.add_to(map_object)
    add_text(
        map_object,
        'Schedule adherence across San Francisco census tracts, 2022–2026',
        'Move the year slider to compare the share of recorded arrivals from one minute '
        'early through four minutes late. Annual values combine quality-passing months; '
        'the study begins in March 2022 and ends in September 2026.',
        'Source: 511 SF Bay historical observed arrivals and SFMTA schedules.',
    )
    MAP_DIR.mkdir(parents=True, exist_ok=True)
    output = MAP_DIR / 'schedule_adherence_over_time.html'
    map_lines = map_object.get_root().render().splitlines(keepends=True)
    html = ''.join(line for line in map_lines if line.strip() != '//else')
    output.write_bytes(html.encode('utf-8'))
    return output


def main():
    access = make_access_map()
    reliability = make_reliability_map()
    print('Saved interactive maps:', access, 'and', reliability)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    for figure in SITE_FIGURES:
        shutil.copy2(figure, FIGURE_DIR / figure.name)
    return [access, reliability]


if __name__ == '__main__':
    main()
