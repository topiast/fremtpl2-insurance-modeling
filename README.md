# fremtpl2-insurance-pricing

EDA and pure-premium modeling for French motor third-party liability insurance using the `freMTPL2` dataset.

## Overview

This repo analyzes the `freMTPL2` insurance dataset and builds a policy-level
XGBoost Tweedie model for **pure premium**: expected claim cost per year of exposure.

The notebook/script works with the two source tables:

- `freMTPL2freq` - policy features, counted claims, and exposure
- `freMTPL2sev` - positive booked claim amounts

## Targets

The main policy-level targets are:

| Target | Meaning | Formula |
|---|---|---|
| `Frequency` | Counted claims per year of exposure | `ClaimNb / Exposure` |
| `PaidSeverity` | Average euro cost per positive paid claim | `ClaimAmountTotal / ClaimCountFromSev` |
| `PurePremium` | Expected loss per year | `ClaimAmountTotal / Exposure` |

## Notebook Contents

The main notebook/script (`fre_mtpl_eda_and_baseline.py`) covers:

1. Data loading and joining the frequency and severity tables
2. Data cleaning and sanity checks
3. Target analysis
4. Numerical and categorical feature analysis
5. Exposure-aware feature/target views
6. Correlation and data limitation checks
7. XGBoost pure-premium modeling with cross-validation and diagnostics

## Data

The data is loaded automatically from [OpenML](https://www.openml.org/) on first run
and cached locally as CSV files.

## Dependencies

Managed via the `data_mining_env` conda environment. The notebook also declares
inline script dependencies:

```text
marimo
matplotlib
numpy
pandas
scikit-learn
seaborn
xgboost
```

## Running the notebook

```bash
conda run -n data_mining_env python -m marimo edit fre_mtpl_eda_and_baseline.py
```
