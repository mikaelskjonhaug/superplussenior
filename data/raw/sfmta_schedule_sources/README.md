# Historical schedule sources

The historical archives used to build
`data/cleaned/sf_tract_month_schedule_sfmta_history.csv` are not stored in Git.
The regional archives came from the 511 SF Bay historical Regional GTFS
endpoint. The archived SFMTA feed supplied August through December 2022 where
the regional files did not contain the required SFMTA schedule.

The builder keeps Muni bus and trolleybus routes, expands their service dates,
assigns stop coordinates directly to 2024 census tracts, and counts scheduled
arrivals by tract-month. `member_hashes.json` records the members and checksums
used for the completed build. Place separately downloaded archives in this
folder only when rebuilding the schedule, then remove them after verifying the
derived CSV.

Run:

```powershell
python data_cleaning\build_dataset.py --build-schedule
```
