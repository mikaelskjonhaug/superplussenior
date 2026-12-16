# Prepared notebook inputs

The notebook reads only `data/cleaned/notebook/`. The files are produced by
`data_cleaning/build_dataset.py`; no cleaning runs inside the notebook.

| Prepared data | Contents |
| --- | --- |
| Tract income | 2024 ACS population, income, poverty, and household income brackets |
| Tract maps | 2024 tract polygons joined to the tract service summary |
| Transit stops | 2026 Muni reference stop locations used for access mapping |
| Street network | Saved OpenStreetMap walking edges used as map context |
| Arrival comparison | Monthly observed and scheduled shares, KL divergence, and KS results |
| Service summary | Weighted tract summaries, correlations, regression coefficients, and metadata |

The manifest `data/notebook_inputs.json` records the generated files, row
counts, sizes, and hashes. It is regenerated only after all 55 tract-month
checkpoints are present.

From the repository root:

```powershell
python data_cleaning\build_dataset.py
python scripts\check_notebook.py --cleaned-only --cwd root
python scripts\check_notebook.py --cleaned-only --cwd notebooks
```

The builder reads tract-level 511 checkpoints, historical GTFS schedules, 2024
ACS data, matching 2024 Census boundaries, the 2026 Muni reference network, and
saved street geometry. Sparse months remain in the main dataset with quality
flags but are excluded from the arrival-distribution tables.
