# Datasets

The datasets used by the experiments are **not** distributed with this repository. This file
explains where each one comes from and how to build the SQLite database the tools expect.

The dataset registry (`experiments/datasets.json`) resolves each dataset to a path under
`datasets/` (e.g. `datasets/wine.db`). A different location can be given with the corresponding
environment variable, listed per dataset below.

| ID | File | Env override | License / access |
|----|------|--------------|------------------|
| D4 | `datasets/wine.db` | `SDG_WINE_DB` | CC BY 4.0 |
| D1 | `datasets/mimic_iii.db` | `SDG_MIMIC_DB` | PhysioNet credentialed access |
| D1-obf | `datasets/mimic_iii_obf.db` | `SDG_MIMIC_OBF_DB` | derived from D1 |
| D2 | `datasets/synthea.db` | `SDG_SYNTHEA_DB` | Apache-2.0 (generated data) |
| D3 | `datasets/brasilian-ecommerce.db` | `SDG_D3_DB` | see Olist / Kaggle terms |

## D4 — Wine Quality

Download `winequality-red.csv` and `winequality-white.csv` from the UCI Machine Learning
Repository ([Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality)), put them in a
directory and import them as tables:

```bash
uv run python scripts/db_creator.py datasets/wine.db <csv-dir>
```

This creates one table per CSV file, named after the file stem (`winequality-red`,
`winequality-white`), as the registry expects.

## D1 — MIMIC-III

MIMIC-III is **credentialed data**: you must complete the PhysioNet training and sign the data
use agreement before you can download it
(<https://physionet.org/content/mimiciii/1.4/>). Download the CSV files and build the database:

```bash
uv run python scripts/db_creator.py datasets/mimic_iii.db <path-to-mimic-csv-dir>
```

Running experiments on D1 means sending (parts of) it to `$SDG_API_BASE`; confirm that the
endpoint is permitted by your PhysioNet data-use agreement first. The experiment scripts enforce
this with the `ALLOW_MIMIC=1` gate.

## D1-obf — obfuscated MIMIC-III

A copy of D1 with table and column names replaced by `T0..`/`C0..`, mapped back to D1 by
position. Build it from D1 with:

```bash
uv run python scripts/rename_tables_and_cols.py datasets/mimic_iii.db datasets/mimic_iii_obf.db
```

## D2 — Synthea

Generate synthetic patient records with [Synthea](https://github.com/synthetichealth/synthea)
(project page: <https://synthea.org>), export to CSV, then:

```bash
uv run python scripts/db_creator.py datasets/synthea.db <path-to-synthea-csv-dir>
```

## D3 — Brazilian e-commerce (Olist)

Download the "Brazilian E-Commerce Public Dataset by Olist" from Kaggle
(<https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce>), then:

```bash
uv run python scripts/db_creator.py datasets/brasilian-ecommerce.db <path-to-olist-csv-dir>
```
