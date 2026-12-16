# Analysis notebook

`sf_income_and_arrival_analysis.ipynb` is the only analysis notebook. It reads
prepared tract tables from `data/cleaned/notebook/` and creates six figures.
It does not read raw data or repeat the cleaning process.

Run `python main.py` from the repository root to rebuild the tract dataset and
execute every notebook cell. An executed copy is written under `outputs/`.

The opening and closing markdown cells document why census tracts are used, why
blocks and block groups are not the main unit, why the 2024 ACS 5-year release
is used, and how the results should be interpreted.
