# fremtpl2-insurance-pricing

Modeling pure premium and claim costs for French motor third-party liability insurance using the freMTPL2 dataset.

## Overview

The **freMTPL2** dataset contains policy-level features and claim records from a French motor insurer. The goal is to model the **pure premium** — the expected claim cost per year of exposure — by separately understanding claim frequency and severity.

The three modeling targets are:

| Target | Meaning | Formula |
|---|---|---|
| `Frequency` | Claims per year of exposure | `ClaimNb / Exposure` |
| `Severity` | Average cost per claim | `ClaimAmountTotal / ClaimNb` |
| `PurePremium` | Expected loss per year | `ClaimAmountTotal / Exposure` |

## Notebook contents

The main notebook (`fre_mtpl_eda_and_baseline.py`) covers:

1. Data loading and joining the frequency and severity tables
2. Data cleaning and sanity checks
3. Target analysis — zero-inflation, heavy tails, empirical CDFs
4. Numerical and categorical feature distributions
5. Exposure-aware target behaviour per feature bin
6. Feature-to-target relationship ranking
7. Correlation analysis
8. XGBoost pure premium baseline model with 5-fold CV, feature importance, and lift chart

## Data

The data is loaded automatically from [OpenML](https://www.openml.org/) on first run and cached locally as CSV files. The two source tables are:

- `freMTPL2freq` — one row per policy (features + claim count + exposure)
- `freMTPL2sev` — one row per claim (claim amount)

## Dependencies

Managed via the `data_mining_env` conda environment. The notebook also declares inline script dependencies (PEP 723):

```
marimo, matplotlib, numpy, pandas, scikit-learn, seaborn
```

## Running the notebook

```bash
conda run -n data_mining_env python -m marimo edit fre_mtpl_eda_and_baseline.py
```
