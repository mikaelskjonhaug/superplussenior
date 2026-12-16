# Recorded versus scheduled bus arrivals by census tract

## Why compare the two distributions?

The SFMTA schedule tells us where bus arrivals were expected. The 511 records tell us where arrivals were recorded. We wanted to know whether the recorded arrivals were spread across San Francisco in the same way the timetable predicted, and which tracts showed the clearest differences.

For each month, we divided a tract’s recorded arrivals by the citywide recorded total and divided its scheduled arrivals by the citywide scheduled total. A share of 0.50% means about 50 out of every 10,000 arrivals were in that tract. Using shares puts months with different total volumes on a common scale. A citywide drop spread proportionally across tracts would leave those shares unchanged. The comparison covers 237 tracts with scheduled service across 50 months that passed the project’s data-quality checks. [Analysis code](../data_cleaning/prepare_analysis.py)

| Percentage | What it counts |
| --- | --- |
| Recorded share used by KS and KL | All arrivals recorded in the tract, divided by all arrivals recorded citywide that month |
| Scheduled share used by KS and KL | All arrivals scheduled in the tract, divided by all arrivals scheduled citywide that month |
| On-time percentage used for punctuality | Recorded arrivals that were on time, divided by recorded arrivals with a usable scheduled time in the same tract and period |

## Why use both KS and KL?

- **KS asks whether the recorded and scheduled shares fall into different patterns across months.** The two series can have a similar average and still differ in how spread out they are, or in how often they fall below a given share. KS measures the largest difference between the two distributions. The paired KS test then checks which differences are large enough to flag.
- **KL asks how far apart the recorded and scheduled shares were within the same month.** It gives a larger score to larger mismatches. Higher and lower recorded shares can cancel in the average signed gap, but both contribute to the KL score. That helps identify tracts with larger month-by-month mismatches.

## What the KS statistic shows

**The inputs to KS are two lists of numbers for each tract.** One list contains 50 recorded monthly shares and the other contains 50 scheduled monthly shares. For example, in March 2022, tract **305.00** had **45,438 recorded arrivals out of 7,494,292 citywide** (0.6063%) and **51,969 scheduled arrivals out of 9,290,168 citywide** (0.5594%). Here are three rows from those two lists.

| Month | Recorded share | Scheduled share | At or below 0.5265% |
| --- | ---: | ---: | --- |
| March 2022 | 0.6063% | 0.5594% | Neither |
| January 2023 | 0.4967% | 0.5140% | Both |
| November 2023 | 0.5059% | 0.5279% | Recorded only |

At approximately **0.5265%**, **40 of the 50 recorded values** and **15 of the 50 scheduled values** were at or below the cutoff. That gives curve heights of 80% and 30%. KS checks all the cutoffs and keeps the biggest vertical gap. Here the gap was **25 out of 50 months**, so **KS D = 0.50**. The tract’s recorded share was at or below this cutoff much more often than its scheduled share. The largest gap between the two shares in a single month was **+0.0469 percentage points** in March 2022.

![Cumulative curves for tract 305.00 showing the 50-percentage-point KS gap between recorded and scheduled monthly arrival shares](figures/tract-ks-kl-cdf.png)

*Figure 1. The two curves show how often tract 305.00’s recorded and scheduled shares were at or below each value on the horizontal axis. The black line marks the largest gap. The heading gives the average KL score across months.*

## What KL divergence shows

**KL scores how far the recorded shares were from the scheduled shares, month by month.** Think of dividing each month’s arrivals between this tract and the rest of the city. If the recorded and scheduled splits match, that month’s KL is zero. Bigger mismatches give higher scores. We averaged those scores across the 50 months.

Tract **105.00** had the highest average KL, **0.000187 nats**. The easier number to picture is its average share. It had about **60 out of every 10,000 recorded arrivals** compared with **67 out of every 10,000 scheduled arrivals**. KL uses all 50 monthly comparisons. The ranked bars below show the direction of the average gap. [Full tract results](../data/cleaned/notebook/per_tract_kl_ks_results.csv)

![Ranked bars for the 12 highest and 12 lowest mean observed-minus-scheduled arrival-share gaps](figures/tract-arrival-share-gaps.png)

*Figure 2. Each bar is a tract’s average recorded share minus its average scheduled share. Bars to the right of zero show a higher recorded share, and bars to the left show a lower one. This view shows the 12 largest gaps in each direction.*

[Download the ranked chart for all 237 tracts](figures/all-tract-arrival-share-gaps.pdf)

## Which tracts stood out?

**Once nearby months are allowed to move together over the data-selected 8-month window, no individual tract remains flagged after the Benjamini–Hochberg correction across 237 tests.** The figures therefore show the size and direction of the observed gaps without labeling individual tracts as statistically confirmed differences. Tract **305.00** has the largest KS distance, and tract **105.00** has the largest average KL divergence. These are descriptive examples for follow-up. [Paired KS results for every tract](tract-ks-paired-inference.csv)

### How sensitive is that list?

We kept the KS statistic and recalculated its p-value using the monthly pairs. We ran 49,999 bootstrap draws under the hypothesis that the recorded and scheduled shares have the same distribution. The bootstrap lets nearby months move together, with the relationship tapering as months get farther apart. The window should match how long a tract's monthly gap stays related to itself. We chose it with the Politis–White method, which estimates the best block length from each series' own autocorrelation; the median across tracts is 8.0 months, so 8 months is the main setting. Two, four, six and twelve months are sensitivity checks. Benjamini–Hochberg is applied across all 237 tracts separately for each window. The monthly gaps are very persistent (median lag-1 autocorrelation 0.91), which is why the data-driven window is longer than the generic n^(1/3) ≈ 3.7 rule of thumb. [Dependent bootstrap method](https://doi.org/10.1111/jtsa.12106); [Politis and White (2004)](https://doi.org/10.1081/ETC-120028836); [Patton, Politis and White (2009)](https://doi.org/10.1080/07474930802459016)

| Bootstrap window | Unadjusted p < 0.05 | Tracts flagged at a 5% false discovery rate | Tracts with Holm-adjusted p < 0.05 |
| --- | ---: | ---: | ---: |
| 2 calendar months | 141 | 103 | 22 |
| 4 calendar months | 81 | 16 | 0 |
| 6 calendar months | 58 | 0 | 0 |
| 8 calendar months (primary, Politis–White) | 50 | 0 | 0 |
| 12 calendar months | 35 | 0 | 0 |

Tract-level significance depends heavily on how long months are assumed to stay related: from 103 corrected flags at two months to none from six months on. At the data-chosen window no tract survives either correction, so we emphasize the KS distance D, the clearest cumulative-curve examples and the mean recorded-minus-scheduled gaps rather than a count of significant tracts. The Holm check flagged no tracts at four months either. The smallest Holm-adjusted p-value at that setting was **0.081**, for tract **204.01**.

The earlier geography-comparison figure retains the ordinary KS results so it can reproduce the original tract-versus-ZIP analysis. That version flagged 31 tracts after correction but treated the monthly samples as independent. It is a legacy sensitivity result, not the project's primary inference. Use the paired results above when discussing evidence of a difference. [Paired samples and the KS test](https://link.springer.com/article/10.1007/s00181-025-02779-0)

## How time enters the comparison

KS and KL use monthly arrival totals. Every valid recorded arrival contributes to its service month, regardless of how early or late it was. A gap can reflect actual differences from the schedule or gaps in what 511 recorded.

SFMTA’s timetable also has a **`trip_id`**. Its `trips.txt` lists trips, and its `stop_times.txt` gives the planned arrival time and stop sequence for each stop on a trip. The project uses these schedule files to count scheduled arrivals. [GTFS schedule reference](https://gtfs.org/documentation/schedule/reference/#stop_timestxt)

For punctuality, the 511 archive has a `trip_id`, a service date, and a stop ID. The cleaner uses all three together to drop duplicate stop observations within each batch. The same observation row already contains `observed_arrival_time` and `scheduled_arrival_time` for that trip and stop, so the code uses those two times directly.

If a bus recorded at **1:25** was scheduled for **1:00** in its row, it was **25 minutes late**. If its row had **1:30** as the scheduled time, it was **5 minutes early**. The on-time window runs from **one minute early to four minutes late**, so both examples fall outside it. A valid arrival without a usable scheduled time still counts toward recorded arrivals. Only records with a usable scheduled time enter the punctuality calculation. [Time and delay calculations](../data_cleaning/clean_511.py)

## Reproduce the figures

Run this command from the repository root using the project’s Python dependencies.

```sh
python -m analysis.test_tract_ks_dependence
python -m analysis.plot_tract_arrival_divergence
```

The [figure generator](../analysis/plot_tract_arrival_divergence.py) reads `data/cleaned/sf_tract_month_transit.csv`. The [paired KS test](../analysis/test_tract_ks_dependence.py) reads the prepared tract-month shares. Both write to `outputs/visualizations/tract_ks_kl/` when run separately. `python main.py` rebuilds the paired results and the website figures under `docs/`.
