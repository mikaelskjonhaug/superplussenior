# Source data

This directory contains compact checkpoints and sensitivity inputs. Large
source archives are downloaded separately and are not stored in Git.

- `transit_tract_monthly/`: tract-month 511 checkpoints created from historical
  Regional GTFS archives with `stop_observations.txt`
- `sfmta_schedule_sources/`: source notes and checksums for the historical GTFS
  archives used to calculate monthly scheduled service
- `acs_2024_sf_tract.csv`: official 2024 ACS 5-year population, income, and
  poverty estimates for 244 San Francisco census tracts
- ACS block-group income tables, Census boundaries, and the reference Muni GTFS
  feed are external inputs used by the documented cleaning scripts
- `sf_2020_census_blocks.json`: official 2020 Census block population and
  internal points for San Francisco, queried from the Census TIGERweb service
Large observed-arrival and schedule archives are not retained. Run
`python -m data_cleaning.download_511_tract 2022-03 2026-09` to download one
month, save its small tract checkpoint, delete the archive, and continue. The
command skips checkpoints already present.

The saved ZIP-month table is used only for the geographic sensitivity check.
