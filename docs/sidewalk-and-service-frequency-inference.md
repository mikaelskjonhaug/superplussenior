# Sidewalk records and frequent Muni service

San Francisco bus and trolleybus stops, using the fall 2026 schedule and the 2014 sidewalk inventory.

This report retains the four-buses-per-hour (15-minute) comparison. It is a
secondary analysis, distinct from the main model's 10-minute-service population
coverage measure. Its inference does not validate the sidewalk matching rule.

## What we compared and why

We asked whether stops near streets with sidewalks recorded on both sides were more likely to have frequent bus service. **Frequent** means an average of at least four scheduled buses per hour on weekdays from 7 to 9 a.m. A **side-specific record** describes one side of the nearby street and leaves the other side unspecified.

Each stop was matched to a DataSF sidewalk record within 50 meters, with priority given to its own street. We compared the share of frequent stops in the two groups with known records. The test allows a difference in either direction. Nearby stops can share sidewalks and bus routes, so we grouped them into roughly 2 km geographic blocks when estimating uncertainty. We repeated the comparison with a shifted grid and with census tracts to see how much the choice of boundaries mattered. We also compared scheduled buses per hour directly to check whether the four-bus cutoff mattered. [Matching and schedule code](../data_cleaning/access_measures.py)

## What we found

About **55 out of 100** stops with both-side records had frequent service, compared with **65 out of 100** stops with side-specific records. The test used the 2,450 stops in those two groups. [Stop-level data](../data/cleaned/notebook/stop_sidewalk_matches.csv)

| Sidewalk record near stop | All stops | Frequent stops | Share frequent |
| --- | ---: | ---: | ---: |
| Both sides recorded | 2,116 | 1,167 | 55.2% |
| Side-specific record | 334 | 217 | 65.0% |
| Unknown | 508 | 316 | 62.2% |
| Unmatched | 1 | 0 | 0.0% |

## What that difference means

The frequent-service share was **9.8 percentage points lower** in the both-sides group. The geographic-cluster bootstrap gave **p = 0.197**. If the two groups had the same underlying rate, about one in five bootstrap draws would produce a test statistic at least as extreme as the one we observed.

The uncertainty range spans about **24 fewer to 4 more frequent stops per 100** in the both-sides group. The observed gap is compatible with chance under the equal-rates model. The comparison of average scheduled buses per hour gave a similar result. These findings concern the 2014 sidewalk records near stops and scheduled service in a single snapshot.

## Statistical details

All contrasts are the both-sides group minus the side-specific group. The intervals account for clustering. The two-sided wild cluster bootstrap used 19,999 draws under equal group rates or means, with one random sign per geographic cluster. [Cluster bootstrap method](https://www.nber.org/papers/t0344)

| Comparison | Difference | 95% confidence interval | Bootstrap p-value |
| --- | ---: | ---: | ---: |
| Share frequent, 34 geographic blocks | −9.8 percentage points | −24.0 to +4.4 | 0.197 |
| Share frequent, 35 shifted blocks | −9.8 percentage points | −22.8 to +3.2 | 0.147 |
| Share frequent, 232 census tracts | −9.8 percentage points | −21.5 to +1.8 | 0.127 |
| Scheduled buses per hour, 34 geographic blocks | −0.77 buses per hour | −2.06 to +0.51 | 0.278 |

The average was 5.34 scheduled buses per hour for stops with both-side records and 6.11 for stops with side-specific records.

## Reproduce the analysis

Run this command from the repository root using the project’s Python dependencies.

```sh
python scripts/test_sidewalk_frequency.py
```

The script reads the prepared stop-level CSV and writes the counts, estimates, and tests to `outputs/sidewalk-frequency-results.json`.
