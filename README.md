# Muni Access and Reliability in San Francisco Neighborhoods

CP101 Final Project, Fall 2026

- **Group:** 1
- **Track:** B (GitHub Pages)
- **Website:** https://mikaelskjonhaug.github.io/superplussenior/
- **Team:** Chris Mach, Tila Tran, Sharlena Nguyen, Mikael Skjonhaug

This project studies whether Muni bus access and reliability differ across San
Francisco and whether those differences are associated with income and poverty.
The cleaned dataset has one row for each census tract and month from March 2022
through September 2026. With 244 tracts and 55 months, a complete build contains
13,420 rows.

The analysis keeps the research question in two parts:

1. Where do 10-minute-service access, recorded sidewalk context, and schedule
   adherence differ across San Francisco?
2. Are those differences associated with tract income and poverty?

## Why census tracts

ZIP codes were replaced because they are postal delivery areas rather than
statistical neighborhoods and can combine areas with meaningfully different
residents and transit conditions. The goal is to use the most granular unit
that still supports defensible demographic and transit measures. Census tracts
provide that balance.

Census blocks are not used because the American Community Survey does not
publish income and poverty estimates at the block level. Block groups do have
these estimates, but they are less suitable as the main unit here. San Francisco
has 681 block groups, including 70 with no stop in the 2026 Muni reference
network. In the 2024 household data, 282 block groups have a household-total
margin of error greater than 30 percent of the estimate. Tracts combine nearby
block groups into 244 areas, leaving only seven with no reference stop and
providing more stable demographic estimates. Block groups can still be used in
a later sensitivity check.

These counts are calculated from the saved 2024 Census block-group boundaries,
the 2024 ACS household estimates, and the 2026 Muni reference feed. The
[website methods](https://mikaelskjonhaug.github.io/superplussenior/#methods)
explain the geography and analysis decisions.

## Why 2024 data

The demographic variables use the 2024 ACS 5-year release. It is the newest
tract-level ACS release available when the pipeline was built. A 2024 5-year
estimate pools survey responses collected from 2020 through 2024; it is not a
single-year 2024 measurement. The pipeline uses matching 2024 Census boundaries
to avoid mixing demographic estimates with a different geography vintage.

The demographic values provide tract context and are repeated across months.
They are not interpreted as monthly changes. The transit observations and
schedules are month-specific.

## Data sources

- [511 SF Bay historical Regional GTFS](https://511.org/open-data/transit) for
  monthly schedules and `stop_observations.txt`. Observed-arrival downloads use
  the required `YYYY-MM-so` historical parameter.
- [2024 ACS 5-year tables](https://www.census.gov/data/developers/data-sets/acs-5year.html)
  for tract population, median household income, poverty, and household income
  brackets.
- [2024 Census TIGER/Line boundaries](https://www.census.gov/geographies/mapping-files/time-series/geo/tiger-line-file.html)
  for the tract geography. The saved block-group file is dissolved by its
  11-digit tract GEOID.
- [2020 Census blocks](https://tigerweb.geo.census.gov/arcgis/rest/services/Census2020/tigerWMS_Census2020/MapServer/10)
  for block population and official internal points used to estimate the share
  of residents near service.
- [SFMTA GTFS](https://www.sfmta.com/reports/gtfs-transit-data) for the reference
  stop inventory used in quarter-mile walk coverage.
- [DataSF sidewalk widths](https://data.sfgov.org/Transportation/Sidewalk-Widths/4g86-grxu)
  for recorded sidewalk conditions near each reference stop.
IRS ZIP data are not used in the tract analysis. Assigning ZIP totals to tracts
would introduce a second geography and create values that the source does not
publish.

## Cleaning process

`data_cleaning/download_511_tract.py` downloads one observed-arrival archive at
a time. It keeps the private 511 key in `.env`, imposes a 6 GB safety limit,
passes the archive directly to the cleaner, and deletes it after a successful
checkpoint unless `--keep-archive` is supplied. Existing checkpoints are skipped,
so an interrupted range resumes at the first missing month.

`data_cleaning/clean_511.py` keeps Muni bus and trolleybus routes, removes stops
with invalid coordinates, assigns stops to 2024 census tracts, reads the large
observation file in 250,000-row chunks, removes canceled and unusable rows,
converts scheduled and observed times to seconds, and summarizes arrivals,
schedule-adherence counts, delays, stops, and service days by tract-month. An
arrival is within the schedule-adherence window when it is no more than one
minute early or four minutes late, matching SFMTA's schedule-based standard.
The cleaner prints the rows affected at each major step.

`data_cleaning/build_dataset.py` creates the complete tract-month grid and joins
observed 511 service, historical scheduled service, 2024 ACS context, tract
area, and quarter-mile population and area coverage for 10- and 15-minute
service.
Sparse months are retained. The dataset includes a service-day flag and a
citywide volume flag.

`data_cleaning/prepare_analysis.py` creates the smaller tables used by the
notebook, including the KL and KS comparisons, tract service summaries, and OLS
results. Analysis tables exclude months below 70 percent of the typical
citywide arrival volume so missing observations are not interpreted as a
service pattern.

`analysis/make_interactive_maps.py` creates the quarter-mile access and sidewalk
context map and the annual schedule-adherence time-slider map used by the Track
B website.

The completed build flags November 2024 through February 2025 for low citywide
volume. All four months remain in the main CSV. Ten of the 244 tracts have no
published ACS median household income. Six receive a labeled estimate from the
summed block-group income brackets, while four with no household estimate remain
missing. The official value, estimate, and source label remain separate.

The earlier ZIP-month table is retained only for a geographic sensitivity
check. Its KL and KS results use the same 50 quality-passing months as the tract
analysis. The quality filter removes months that fail either the citywide volume
check or the 20-service-day check. The higher median ZIP-level KL value is
treated as evidence that
aggregation changes the statistic, which is the modifiable areal unit problem.
Census tracts remain primary because the research question concerns local
variation rather than whichever geography produces a stronger result.

The KS tables retain raw p-values and also apply the Benjamini-Hochberg
correction within each geography. Figures use the corrected flag so the many
simultaneous tract tests do not inflate the expected false discovery rate.
Service correlations use Spearman's rho because ranks are less sensitive than
Pearson correlation to a few unusual tracts.

The OLS models use one summary row per tract rather than treating a repeated
ACS value as 55 separate observations. The preferred access predictor is the
estimated percentage of the 2020 tract population within a quarter mile of
10-minute service. Tract-area coverage, 15-minute coverage, stop density, and
per-resident models remain sensitivity checks. The uncertainty ranges use
HC3 robust standard errors. HC3 is a standard adjustment that allows the
unexplained variation to be larger in some tracts than in others, which is
appropriate because tract populations and service levels vary widely.
Coefficients are scaled to changes that are easy to interpret: 10 coverage
percentage points, $10,000 in median income, and 5 percentage points in poverty.

The 2026 stop inventory is only a reference for physical access. Historical
scheduled and observed metrics use each month’s own 511 feed.

`data_cleaning/access_measures.py` distinguishes the number of stops from how
often buses serve them. It counts scheduled weekday buses from 7 to 9 AM in the
fall 2026 SFMTA feed. The primary threshold is six buses per hour, or service
about every 10 minutes. Four buses per hour, or 15-minute service, remains a
sensitivity measure. These are stop-level measures rather than SFMTA route
classifications. Stops are assigned to census tracts,
and service is reported per stop and per 1,000 residents. Per-resident rates
require positive population; zero or missing denominators produce missing rates,
not dropped tracts. Census special-use areas are flagged, retained, and excluded
only in an explicit per-resident model sensitivity comparison. That comparison
shows the per-resident schedule-adherence association is not robust to geographic
eligibility; this population eligibility change does not alter coverage models. The
[website methods](https://mikaelskjonhaug.github.io/superplussenior/#access-methods)
document the rationale, sources, and sample counts. Stop consolidation can trade
a longer walk for faster service.

The preferred access measure buffers 10-minute-service stops by a quarter mile
and estimates the percentage of residents covered. Each 2020 Census block's
population is assigned to its official internal point, and the tract percentage
is the population at points inside the buffers divided by total block population.
A quarter mile is used as an approximate five-minute walk, while the weekday 7
to 9 AM window provides a consistent high-demand comparison. Straight-line
buffers are transparent and reproducible, but barriers and indirect street
routes can make actual walks longer. Assigning a block's population to one point
is an approximation, and the 2020 population distribution is not an exact
picture of where residents lived in 2026. Tract-area coverage remains a
sensitivity measure and exposes the effect of water and nonresidential land.
The access measures use the 2026 reference schedule and are not presented as
historical access for every month.

Of the 2,979 reference stops, 1,210 have at least six scheduled buses per hour
and 1,720 have at least four. Estimated 10-minute-service population coverage
reaches essentially 100 percent in 137 of the 241 tracts with a nonzero 2020
population, compared with 156 under the 15-minute threshold. Three zero-population
tracts remain missing rather than being assigned zero access. The corresponding
area-coverage counts are 109 and 130 of 244 tracts.

The access measures describe different conditions. The access chart reports
complete-pair correlations and sample sizes separately for stop rates, estimated
10-minute-service population coverage, service frequency, and adherence.
Only per-resident rates require positive population. Stop quantity, service
reach, frequency, and reliability should be
reported separately rather than treated as one transit-access score.

Ten tracts report $250,001 for median household income. This is the ACS top code
for $250,000 or more, not a precise estimate above that threshold.

The access script also matches each stop to the nearest record in DataSF's 2014
sidewalk-width study within 50 meters, preferring the street named in the stop.
It saves the match distance and whether the street names matched. Width zero is
kept as unknown rather than interpreted as no sidewalk. A directional record is
labeled `side-specific record` because the source does not establish the
condition of the opposite side. The percentage recorded on both sides uses all
stops as its denominator, while unknown and unmatched records are reported
separately.

The sidewalk comparison adds a second access dimension: whether the immediate
street context recorded near a stop supports pedestrian access. The primary
comparison separates 10-minute-service stops from other bus stops; the
15-minute indicator remains in the saved stop table for sensitivity work. This
does not establish that higher-frequency stops have better sidewalk context.
It also does not measure a continuous walking
route from a residence to a stop, so it is interpreted alongside, not as a
replacement for, quarter-mile 10-minute-service population coverage.

The 2026 schedule is a reference snapshot, not a historical measure for every
month. Its tract service ranking has a Spearman correlation of 0.97 with the
available late-2022 schedules. This supports its use for relative access
comparisons while preserving that limitation.

## Decision notes

These choices are not covered above.

- **Projection.** All distances and areas use EPSG:7131 (NAD83(2011) / San
  Francisco CS13), a local projection in meters, so quarter-mile buffers and
  tract areas are measured with little distortion.
- **Modes.** Only Muni bus and trolleybus routes are kept. The question is about
  bus service, and rail, streetcar and cable car run on separate rights-of-way
  with different causes of delay.
- **Regional feed filter.** The 511 feed is regional, so stops outside a San
  Francisco bounding box are removed before the tract join.
- **Stops near the city line.** No reference stop falls in two tracts. Twenty
  stops lie just south of the county line; they are left out of tract stop
  counts but kept in the walk-coverage buffers, because residents near the line
  can walk to them.
- **Duplicates.** Repeated trip-date-stop keys are removed within each
  250,000-row chunk, and the removed count is printed for each month. The saved
  checkpoints cannot reveal duplicates split across chunks, so the project does
  not claim a global duplicate count without the original monthly archive.
- **Times past midnight.** GTFS writes late trips as times such as 25:10, so delays
  beyond plus or minus 12 hours are shifted by 24 hours instead of being read as
  day-long delays.
- **Typical volume.** The volume check compares each month with the median of
  months that have at least 20 citywide service days, because the median is not
  pulled down by the broken months.
- **Pooling months.** Tract values sum arrivals and stop-days across quality months
  before dividing, so a thin month cannot move a tract as much as a full month.
- **Yearly slider map.** Monthly tract adherence is noisy, so the slider shows
  yearly values from quality-passing months.
- **Income and poverty together.** Income measures household resources and
  poverty measures need. They are related (Spearman rho = -0.70) but not
  identical, so the models include both.
- **Two outcomes.** Arrivals per stop per service day describes how much service
  each stop receives. Schedule adherence describes whether that service keeps
  time.

## Robustness and model checks

`analysis/robustness_checks.py` runs after the access measures and writes four
tables to `data/cleaned/notebook/`.

- **Multiple testing** (`correlations_bh.csv`). Benjamini-Hochberg is applied
  across the 20 income and poverty correlations from the service and access
  tables, including both 10- and 15-minute stop rates. Two remain significant:
  primary population coverage with income (rho = -0.21, q = 0.020) and poverty
  with schedule adherence (rho = -0.19, q = 0.035). Income with arrivals per
  stop (p = 0.013) does not survive (q = 0.066). Each pair uses its own available
  measures; the former 500-resident filter is not reapplied to these comparisons.
- **Monthly dependence** (`monthly_dependence.csv`). Each tract's monthly gap between recorded and scheduled
  shares is very persistent (median lag-1 autocorrelation 0.91). The ordinary
  two-sample KS test treats months as independent, so its p-values are likely too
  small and the 31 flags from that version are treated as exploratory. The paired
  bootstrap keeps recorded and scheduled values paired and allows nearby months
  to move together. Its window is chosen from the data: the median Politis-White
  block length of the monthly gaps is 8.0 months. With that window, 50 tracts
  have unadjusted p < 0.05 and none survives Benjamini-Hochberg or Holm
  correction. Corrected flags fall from 103 at two months and 16 at four months
  to none at six, eight or twelve, so tract-level significance depends heavily
  on the assumed dependence. The report therefore leads with KS D and mean gaps,
  and treats large observed gaps as descriptive leads for follow-up, not confirmed differences.
- **Thresholds** (`threshold_sensitivity.csv`). Every volume cutoff from 40 to 80
  percent of typical excludes the same four months. Minimum populations of 0,
  250, 500 or 1,000 change the two tested socioeconomic/service correlations by
  less than 0.02. That does not establish robustness of per-resident models:
  their separate special-use comparison changes the adherence inference.
  Excluding top-coded incomes changes the primary coverage coefficient for
  service quantity from 7.17 to 7.08, with both intervals above zero; the
  adherence interval crosses zero in both samples. Nine top-coded tracts are
  in the complete-case models (236 cases become 227), out of ten in the data.

The standalone OLS and sidewalk-inference scripts are supplemental analyses.
`main.py` runs the paired bootstrap because it provides the primary KS inference
after accounting for paired and serially related months. The ordinary KS result
is retained only to reproduce the earlier geography comparison.

## Reproduce the analysis

Use Python 3.12 from the repository root.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Run the complete analysis from the committed cleaned dataset:

```powershell
python main.py
```

This verifies the prepared inputs, recreates the statistical results, figures,
and maps, and executes the notebook. The large source archives are not stored
in Git. The cleaning scripts and audit remain in the repository so the steps
used to create the tract-month CSV are documented and reviewable.

Rebuilding the cleaned dataset is optional and requires separately downloaded
source files. Create `.env` with the private key:

```text
TRANSIT_511_API_KEY=your_key_here
```

The 511 command processes one archive at a time, saves a small checkpoint, and
deletes the archive. Historical schedule and reference GTFS files must also be
downloaded from their sources before requesting a raw-data rebuild.

```powershell
python data_cleaning\download_tract_acs.py
python -m data_cleaning.download_511_tract 2022-03 2026-09
python data_cleaning\build_dataset.py --build-schedule
python main.py --rebuild-data
```

The committed analysis dataset is
`data/cleaned/sf_tract_month_transit.csv`. An incomplete run is written to
`data/cleaned/sf_tract_month_transit_partial.csv` and does not execute the final
notebook.

## Outputs

- `data/cleaned/sf_tract_month_transit.csv`: tract-month analysis dataset
- `data/cleaned/sf_tract_month_schedule_sfmta_history.csv`: historical scheduled
  Muni service by tract-month
- `data/raw/sf_zip_month_transit_comparison.csv`: saved ZIP-month sensitivity
  input
- `data/cleaned/notebook/`: prepared analysis tables and map layers
- `data/cleaned/notebook/tract_access_measures.csv`: frequency and sidewalk
  measures by tract
- `data/cleaned/notebook/stop_sidewalk_matches.csv`: stop-level sidewalk match
  category, distance, and street-name check
- `data/cleaned/notebook/access_measure_correlations.csv`: Spearman comparisons
  with income and poverty
- `data/cleaned/notebook/service_model_coefficients.csv`: tract OLS estimates
  and HC3 confidence intervals
- `data/cleaned/notebook/service_model_summary.csv`: tract OLS fit statistics
- `data/cleaned/notebook/correlations_bh.csv`, `monthly_dependence.csv` and
  `threshold_sensitivity.csv`: robustness and model checks
- `outputs/sf_income_and_arrival_analysis.executed.ipynb`: executed notebook
- `docs/figures/`: notebook figures and copies of the access figures, shown on the GitHub Pages site
- `outputs/visualizations/`: access-measure figures
- `docs/maps/`: two standalone interactive maps created by `main.py`
- `docs/tract-ks-paired-inference.csv`: dependence-aware KS results and sensitivity windows

## Run checks

```powershell
python -m unittest discover -s tests -v
python main.py --skip-notebook
```

The analysis is descriptive and correlational. Tracts still contain variation
among residents, neighboring tracts are related to one another, ACS estimates
have sampling error, and a repeated 2024 demographic estimate cannot measure
monthly demographic change.
