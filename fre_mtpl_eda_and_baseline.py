# /// script
# dependencies = [
#     "marimo",
#     "matplotlib",
#     "numpy",
#     "pandas",
#     "scikit-learn",
#     "seaborn",
#     "xgboost",
# ]
# requires-python = ">=3.10"
# ///

import marimo

__generated_with = "0.23.2"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns
    from sklearn.datasets import fetch_openml

    sns.set_theme(style="whitegrid", context="notebook")
    pd.options.display.max_columns = 100
    pd.options.display.float_format = "{:,.4f}".format
    return Path, fetch_openml, mo, np, pd, plt, sns


@app.cell
def _(mo):
    mo.md("""
    # French Motor Portfolio EDA

    ## What is this dataset?

    The **French Motor Third-Party Liability** (freMTPL) data is a classic insurance
    dataset published on OpenML. It comes in two tables:

    - **`freMTPL2freq`** - one row per *policy*, with driver/vehicle/location features,
      the number of claims (`ClaimNb`), and the time the policy was on risk (`Exposure`,
      in years).
    - **`freMTPL2sev`** - one row per individual *claim*, with the euro amount paid.

    ## What we want to end up with

    A single **policy-level table** where, for every policy, we know its features, how
    long it was exposed, how many claims it had, and how much those claims cost. From
    that we derive the three quantities an insurance pricing model usually cares about:

    | Target | Meaning | Formula |
    |---|---|---|
    | `Frequency` | Claims per year of exposure | `ClaimNb / Exposure` |
    | `PaidSeverity` | Average euro cost per positive paid claim | `ClaimAmountTotal / ClaimCountFromSev` |
    | `PurePremium` | Expected loss per year | `ClaimAmountTotal / Exposure` |

    ## Why do EDA before modeling?

    Insurance data has three characteristics that break naive analyses:
    1. Most policies have **no claims at all** (huge zero-inflation).
    2. Policy `Exposure` is uneven - some policies are only on risk for a few weeks, so
       raw counts are misleading. Everything must be weighted by exposure.
    3. Claim amounts are **extremely heavy-tailed** - one big fire or bodily-injury claim
       can dwarf thousands of small fender-benders.

    This notebook walks through the data step by step, explaining what we're looking at
    before each view and summarizing what to take away from it after.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Step 1 - Load the data

    We look for local CSV copies of the two tables first; if they aren't there we
    download them from OpenML and cache them to disk so subsequent runs are fast.
    """)
    return


@app.cell
def _(Path):
    data_dir = Path(".")
    freq_path = data_dir / "freMTPL2freq.csv"
    sev_path = data_dir / "freMTPL2sev.csv"
    modeling_path = data_dir / "freMTPL2_modeling_table.csv"
    return freq_path, modeling_path, sev_path


@app.cell
def _(fetch_openml, freq_path, pd, sev_path):
    def load_or_download() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
        notes: list[str] = []

        if freq_path.exists():
            freq_df = pd.read_csv(freq_path)
            notes.append(f"Loaded frequency data from `{freq_path.name}`.")
        else:
            freq_df = fetch_openml(data_id=41214, as_frame=True)["data"]
            freq_df.to_csv(freq_path, index=False)
            notes.append(
                f"Downloaded frequency data from OpenML and saved `{freq_path.name}`."
            )

        if sev_path.exists():
            sev_df = pd.read_csv(sev_path)
            notes.append(f"Loaded severity data from `{sev_path.name}`.")
        else:
            sev_df = fetch_openml(data_id=41215, as_frame=True)["data"]
            sev_df.to_csv(sev_path, index=False)
            notes.append(
                f"Downloaded severity data from OpenML and saved `{sev_path.name}`."
            )

        return freq_df, sev_df, notes

    freq_raw, sev_raw, load_notes = load_or_download()
    return freq_raw, load_notes, sev_raw


@app.cell
def _(mo):
    mo.md("""
    ## Step 2 - Clean the data and join the two tables

    A few housekeeping tasks before we can analyse anything:

    1. **Strip stray quote characters.** OpenML serialises some string categories with
       embedded `'` characters (e.g. `'Regular'` instead of `Regular`). We remove those.
    2. **Cast types.** `IDpol` is the policy identifier and needs to be numeric so the
       two tables join cleanly.
    3. **Aggregate severity to policy level.** `freMTPL2sev` has one row per *claim*,
       but our features live at policy level, so we roll it up: sum of claim amounts,
       count of claim rows, and average amount per policy.
    4. **Left-join severity onto frequency.** Policies with no claims will get `NaN` on
       the severity side - we fill those with `0`.
    5. **Build the three pricing targets** (`Frequency`, `PaidSeverity`,
       `PurePremium`) plus two binary flags: `HasClaim` for "any counted claim event"
       and `HasPositiveClaimAmount` for "any positive paid loss in the severity
       snapshot". We also keep a diagnostic `ClaimCountMatch` telling us whether the
       claim count from the two tables agrees for each policy.
    6. **Derive a consistent claim count** (`ClaimNb_consistent`) that applies the
       scikit-learn convention of setting `ClaimNb = 0` whenever `ClaimAmountTotal = 0`.
       It's stored next to the raw `ClaimNb` so downstream modeling can choose either
       convention - see the "Data limitations and assumptions" section for context.
    """)
    return


@app.cell
def _(freq_raw, np, pd, sev_raw):
    freq = freq_raw.copy()
    sev = sev_raw.copy()

    freq["IDpol"] = pd.to_numeric(freq["IDpol"], errors="coerce").astype("Int64")
    sev["IDpol"] = pd.to_numeric(sev["IDpol"], errors="coerce").astype("Int64")

    for frame in (freq, sev):
        object_cols = frame.select_dtypes(include="object").columns
        for col in object_cols:
            frame[col] = frame[col].astype(str).str.strip("'")

    for col in ["ClaimNb", "Exposure", "VehPower", "VehAge", "DrivAge", "BonusMalus", "Density"]:
        if col in freq.columns:
            freq[col] = pd.to_numeric(freq[col], errors="coerce")

    if "ClaimAmount" in sev.columns:
        sev["ClaimAmount"] = pd.to_numeric(sev["ClaimAmount"], errors="coerce")

    sev_agg = (
        sev.groupby("IDpol", as_index=False)
        .agg(
            ClaimAmountTotal=("ClaimAmount", "sum"),
            ClaimCountFromSev=("ClaimAmount", "size"),
            AvgClaimAmountFromSev=("ClaimAmount", "mean"),
        )
    )

    df = freq.merge(sev_agg, on="IDpol", how="left")
    df["ClaimAmountTotal"] = df["ClaimAmountTotal"].fillna(0.0)
    df["ClaimCountFromSev"] = df["ClaimCountFromSev"].fillna(0).astype(int)
    df["AvgClaimAmountFromSev"] = df["AvgClaimAmountFromSev"].fillna(0.0)

    exposure_safe = df["Exposure"].replace(0, np.nan)
    paid_claim_count_safe = df["ClaimCountFromSev"].replace(0, np.nan)

    df["Frequency"] = df["ClaimNb"] / exposure_safe
    df["HasClaim"] = (df["ClaimNb"] > 0).astype(int)
    df["ClaimCountMatch"] = df["ClaimNb"] == df["ClaimCountFromSev"]

    # Scikit-learn-style consistency rule: zero-out ClaimNb when the severity snapshot
    # shows no positive amount. Kept alongside the raw ClaimNb so downstream modeling
    # can choose either convention. See "Data limitations and assumptions" section.
    df["ClaimNb_consistent"] = df["ClaimNb"].where(df["ClaimAmountTotal"] > 0, 0)
    df["HasClaim_consistent"] = (df["ClaimNb_consistent"] > 0).astype(int)
    df["Frequency_consistent"] = df["ClaimNb_consistent"] / exposure_safe

    # PaidSeverity is only meaningful on policies with a positive paid amount. We keep
    # zeros outside that subset so the merged table stays rectangular, but all later
    # summaries and models filter on HasPositiveClaimAmount explicitly.
    df["PaidSeverity"] = (df["ClaimAmountTotal"] / paid_claim_count_safe).fillna(0.0)
    df["PurePremium"] = df["ClaimAmountTotal"] / exposure_safe
    df["HasPositiveClaimAmount"] = (df["ClaimAmountTotal"] > 0).astype(int)

    feature_cols = [
        "IDpol",
        "Exposure",
        "VehPower",
        "VehAge",
        "DrivAge",
        "BonusMalus",
        "VehBrand",
        "VehGas",
        "Area",
        "Density",
        "Region",
    ]
    target_cols = [
        "ClaimNb",
        "ClaimCountFromSev",
        "ClaimNb_consistent",
        "ClaimAmountTotal",
        "Frequency",
        "Frequency_consistent",
        "PaidSeverity",
        "PurePremium",
        "HasClaim",
        "HasPositiveClaimAmount",
        "HasClaim_consistent",
    ]

    model_df = df[feature_cols + target_cols].copy()
    return df, freq, model_df, sev


@app.cell
def _(load_notes, model_df, modeling_path):
    model_df.to_csv(modeling_path, index=False)

    _notes_md = "\n".join(f"- {note}" for note in load_notes)
    data_access_md = f"""
    ## Data Access

    {_notes_md}

    Saved the policy-level modeling table to `{modeling_path.name}`.
    """
    return (data_access_md,)


@app.cell
def _(data_access_md, mo):
    mo.md(data_access_md)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Step 3 - Sanity-check the join

    ### What we're doing

    The two source tables were produced independently: `ClaimNb` in the frequency table
    counts how many claims *supposedly* happened on a policy, while the severity table
    records each individual *payment*. Before we trust any downstream target we compare
    the two sources of truth.

    For every policy we check whether `ClaimNb` (from the freq table) equals
    `ClaimCountFromSev` (rows we counted in the sev table). A well-joined, complete
    dataset would match 100% of the time.
    """)
    return


@app.cell
def _(df, freq, pd, sev):
    _claim_policy_mask = df["ClaimNb"] > 0
    summary = pd.DataFrame(
        [
            ("Frequency rows", len(freq)),
            ("Severity rows", len(sev)),
            ("Merged policy rows", len(df)),
            ("Claim-bearing policy rows", _claim_policy_mask.sum()),
            ("Total claims from frequency table", df["ClaimNb"].sum()),
            ("Total claim rows in severity table", len(sev)),
            ("Total claims counted from severity table", df["ClaimCountFromSev"].sum()),
            ("Total claim amount", df["ClaimAmountTotal"].sum()),
            ("Overall exact claim-count match share", df["ClaimCountMatch"].mean()),
            (
                "Claim-policy exact count match share",
                df.loc[_claim_policy_mask, "ClaimCountMatch"].mean(),
            ),
            (
                "Claim policies with no severity row",
                (
                    ((_claim_policy_mask) & (df["ClaimCountFromSev"] == 0)).sum()
                    / _claim_policy_mask.sum()
                ),
            ),
            ("Share of policies with claims", df["HasClaim"].mean()),
            ("Share of policies with positive paid loss", df["HasPositiveClaimAmount"].mean()),
            ("Average exposure", df["Exposure"].mean()),
        ],
        columns=["Metric", "Value"],
    )
    return (summary,)


@app.cell
def _(mo, summary):
    mo.vstack([mo.md("## Merge Validation Summary"), summary])
    return


@app.cell
def _(mo):
    mo.md("""
    ### Findings from the join

    - **Portfolio size:** 678,013 policies total, of which only **5.0%** (~34k) have any
      claims. That's the zero-inflation we warned about in the intro.
    - **Count / amount alignment is imperfect by design, not by bug.** Overall the
      match share looks high (~96%) because it's dominated by the huge zero-claim
      majority. Restricted to policies that *did* have a claim, only **~73%** of
      counts agree between the two tables - about **27%** of claim policies show
      `ClaimCountFromSev = 0`.
    - **This is a documented property of the dataset.** The two tables are built from
      different accounting views. `freMTPL2freq` counts claim *events* observed during
      exposure; `freMTPL2sev` is a claim-amount **valuation snapshot** - the manual
      describes `ClaimAmount` as "the cost of the claim, seen as at a recent date".
      Some counted claims therefore have no positive amount in the extract because
      they were zero-valued (e.g. under the French **IRSA-IDA** convention, which
      fixes certain amounts to conventional values), not yet developed/paid, or
      otherwise excluded from the snapshot. Scikit-learn's official freMTPL example
      explicitly works around this by forcing `ClaimNb = 0` wherever
      `ClaimAmount = 0`, "so that frequency and severity are more consistent".
    - **Total claim amount** is ~€59.9M across ~26.6k claim rows in the severity table.

    ### What this means for modeling

    The take-away is not "the data is broken" but "pick a consistency convention and
    document it". A standard recipe that matches the literature:

    - **Frequency signal:** use `ClaimNb` as-is - it is the authoritative event count.
      Even if you annualise it for EDA, keep exposure front-and-center when fitting
      the final model.
    - **Severity model:** restrict to policies with `ClaimAmountTotal > 0` (matches
      the scikit-learn example), and use `ClaimCountFromSev` rather than `ClaimNb` as
      the paid-claim denominator. This avoids conditioning on counted events whose
      booked cost at the snapshot is zero.
    - **Pure-premium model:** either (a) fit a Tweedie model directly on the raw
      joined `PurePremium`, accepting the zero-cost claims as legitimate zeros at the
      valuation date; or (b) apply the scikit-learn consistency rule - set
      `ClaimNb := 0` whenever `ClaimAmountTotal = 0` - and model from there. Document
      whichever rule you adopt.

    To support either choice we'll derive a `ClaimNb_consistent` column further down,
    alongside the original `ClaimNb`.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ### Zooming in: what do the mismatches look like?

    We group the mismatched claim policies by their `(ClaimNb, ClaimCountFromSev)` pair
    and count how often each pattern shows up. This tells us *which kind* of mismatch
    dominates - missing severity rows, or something weirder like duplicate severity rows.
    """)
    return


@app.cell
def _(df, mo):
    _claim_df = df.loc[df["ClaimNb"] > 0, ["ClaimNb", "ClaimCountFromSev"]].copy()
    _mismatch_patterns = (
        _claim_df.assign(match=_claim_df["ClaimNb"] == _claim_df["ClaimCountFromSev"])
        .loc[lambda x: ~x["match"]]
        .groupby(["ClaimNb", "ClaimCountFromSev"], observed=False)
        .size()
        .reset_index(name="policy_count")
        .sort_values("policy_count", ascending=False)
        .head(10)
    )
    _mismatch_patterns["share_of_claim_policies"] = (
        _mismatch_patterns["policy_count"] / len(_claim_df)
    )
    mo.vstack([mo.md("### Top claim-count mismatch patterns"), _mismatch_patterns])
    return


@app.cell
def _(mo):
    mo.md("""
    **Finding:** nearly every mismatch is of the form `ClaimNb = 1, ClaimCountFromSev = 0`
    (and the multi-claim analogues). There are essentially **no spurious extras on the
    severity side** - when the tables disagree, it's because events counted in the
    frequency table have **no positive amount recorded in the severity snapshot**.
    This is consistent with the valuation-snapshot interpretation of `freMTPL2sev`:
    such claims are either booked at zero cost (e.g. IRSA-IDA conventional
    settlements) or not yet developed at the snapshot date. We address this by using
    `ClaimNb` as the frequency target and either filtering to positive amounts for
    severity, or applying the `ClaimNb := 0 if amount = 0` consistency rule (see the
    derived column below).
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Step 4 - Schema and missingness

    ### What we're doing

    For every column of the merged table we print dtype, missing count, missing share,
    and number of unique values. This is the fastest way to catch:

    - columns loaded with the wrong type (e.g. numeric read as string),
    - columns that are sparser than we thought,
    - high-cardinality categoricals that need special encoding.
    """)
    return


@app.cell
def _(df, pd):
    schema_df = pd.DataFrame(
        {
            "column": df.columns,
            "dtype": [str(dtype) for dtype in df.dtypes],
            "missing_count": df.isna().sum().values,
            "missing_share": df.isna().mean().values,
            "unique_values": [df[col].nunique(dropna=True) for col in df.columns],
        }
    ).sort_values(["missing_share", "column"], ascending=[False, True])
    return (schema_df,)


@app.cell
def _(mo, schema_df):
    mo.vstack([mo.md("## Schema And Missingness"), schema_df])
    return


@app.cell
def _(mo):
    mo.md("""
    ### Findings

    - **No missing values** anywhere in the source features - nice, no imputation needed
      for the raw fields.
    - **`Region`** has 22 levels and **`VehBrand`** has 11 - both high enough that we'll
      want target/ordinal encoding rather than blind one-hot for tree models that care
      about cardinality.
    - **`Density`** is a heavily-skewed integer ranging up to 27,000 inhabitants/km²
      (Paris-scale). We'll want a `log` transform so the model sees this on a more
      stable scale.
    """)
    return


@app.cell
def _(df, np):
    insurance_numeric_features = [
        "Exposure",
        "VehPower",
        "VehAge",
        "DrivAge",
        "BonusMalus",
        "Density",
    ]
    numeric_target_features = ["VehPower", "VehAge", "DrivAge", "BonusMalus", "Density"]
    insurance_categorical_features = ["VehBrand", "VehGas", "Area", "Region"]
    merge_preview = df.head(10)
    return (
        insurance_categorical_features,
        insurance_numeric_features,
        merge_preview,
        numeric_target_features,
    )


@app.cell
def _(mo):
    mo.md("""
    ## Step 5 - Eyeball the merged table

    A quick `head(10)` of the final modeling frame so we can visually confirm that rows
    look sane: features populated, claim totals lining up, pricing targets filled in.
    """)
    return


@app.cell
def _(merge_preview, mo):
    mo.vstack([mo.md("### Preview of the merged policy-level table"), merge_preview])
    return


@app.cell
def _(mo):
    mo.md("""
    ## Step 6 - Target analysis

    ### What we're doing

    Before we look at features we need to understand what our **targets** look like.
    Insurance targets have three pathologies that will drive every modeling decision:

    1. **Zero-inflation.** Most policies never claim.
    2. **Heavy tails.** The few policies that do claim can claim *a lot*.
    3. **Exposure dependence.** A policy on risk for two weeks is not comparable to one
       on risk for a full year.

    We start with a headline table of summary statistics, then zoom in on quantiles of
    the *positive* (non-zero) part of each target, then look at the most common claim
    amounts to see whether any suspicious "lump-sum" values dominate.
    """)
    return


@app.cell
def _(df, mo, pd, sev):
    _target_summary = pd.DataFrame(
        [
            ("Policies with no counted claims", (df["ClaimNb"] == 0).mean()),
            ("Policies with at least one counted claim", df["HasClaim"].mean()),
            ("Policies with positive paid loss", df["HasPositiveClaimAmount"].mean()),
            ("Policies with zero pure premium", (df["PurePremium"] == 0).mean()),
            ("Average claim count per policy", df["ClaimNb"].mean()),
            ("Portfolio claim frequency (ClaimNb / Exposure)", df["ClaimNb"].sum() / df["Exposure"].sum()),
            (
                "Average policy paid severity for positive-loss policies",
                df.loc[df["HasPositiveClaimAmount"] == 1, "PaidSeverity"].mean(),
            ),
            ("Average claim-level severity", sev["ClaimAmount"].mean()),
            ("Exposure-weighted mean pure premium", df["ClaimAmountTotal"].sum() / df["Exposure"].sum()),
            ("Unweighted mean pure premium", df["PurePremium"].mean()),
            ("Median pure premium", df["PurePremium"].median()),
            ("95th percentile pure premium", df["PurePremium"].quantile(0.95)),
        ],
        columns=["Target metric", "Value"],
    )
    mo.vstack([mo.md("### 6a - Headline target summary"), _target_summary])
    return


@app.cell
def _(mo):
    mo.md("""
    ### Findings - headline targets

    - **5.0% of policies have at least one counted claim event, but only 3.68% have a
      positive paid loss.** Those are different targets and should stay separate in
      both EDA and modeling.
    - **96.3% of policies have zero `PurePremium`.** That lines up with the positive-loss
      rate, not the counted-claim rate: counted-but-unpaid claims still land at
      `PurePremium = 0` in this valuation snapshot.
    - **Portfolio frequency is ~0.101 claims per exposure-year**, whereas the simple
      mean of policy-level `ClaimNb / Exposure` is much larger because short exposures
      annualise noisily. Use exposure-weighted rates for descriptive summaries.
    - **Average paid severity (~€2,250)** is far above **median pure premium (€0)** and
      even above the 95th percentile. That's the heavy tail talking.
    - **`ClaimAmount` mean (~€2,280) vs. median (€1,172)** - the mean is ~2× the
      median, another classic heavy-tail signal.

    ### How to use this
    - For frequency: don't compare raw counts across policies without respecting
      exposure.
    - For severity: stay on the positive-loss subset and use `ClaimCountFromSev` as the
      paid-claim denominator.
    - For pure premium: a Tweedie objective is a good match because it can model a mass
      at zero plus a continuous positive tail in one go.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ### 6b - Quantiles of the *positive* part of each target

    The mean is dominated by a few huge claims, so mean-based summaries can be
    misleading. Here we filter each target to positive values only and print the
    quantile ladder. That tells us what a "typical" claim policy actually looks like
    versus the tail.
    """)
    return


@app.cell
def _(df, mo, pd, sev):
    _positive_target_quantiles = pd.DataFrame(
        {
            "quantile": ["10%", "25%", "50%", "75%", "90%", "95%", "99%"],
            "Frequency>0": df.loc[df["Frequency"] > 0, "Frequency"]
            .quantile([0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
            .values,
            "PaidSeverity>0": df.loc[df["HasPositiveClaimAmount"] == 1, "PaidSeverity"]
            .quantile([0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
            .values,
            "PurePremium>0": df.loc[df["PurePremium"] > 0, "PurePremium"]
            .quantile([0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
            .values,
            "ClaimAmount": sev["ClaimAmount"]
            .dropna()
            .quantile([0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
            .values,
        }
    )
    mo.vstack([mo.md("### Positive-target quantiles"), _positive_target_quantiles])
    return


@app.cell
def _(mo):
    mo.md("""
    **Finding:** between the 99th percentile and the maximum, `ClaimAmount` jumps from
    ~€17k to several *million* euros (at max) - the maximum is orders of magnitude larger than the
    bulk. This is why raw MSE on euro scale is a poor loss here: it will fixate on a
    handful of extreme claims. Prefer either a robust loss, a Tweedie-style objective,
    or top-claim capping.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ### 6c - Most common claim amounts

    If a handful of values dominate the claim amounts, it usually means the insurer
    books certain kinds of payouts at a standardised price (think: windscreen
    replacement, admin fees, statutory flat-rates). This is worth knowing because
    those clusters show up as spikes in histograms and can confuse smooth-distribution
    assumptions.
    """)
    return


@app.cell
def _(mo, sev):
    _common_claim_amounts = (
        sev["ClaimAmount"]
        .value_counts()
        .head(10)
        .rename_axis("ClaimAmount")
        .reset_index(name="claim_count")
    )
    _common_claim_amounts["share_of_claim_rows"] = (
        _common_claim_amounts["claim_count"] / len(sev)
    )
    mo.vstack([mo.md("### Most common claim amounts"), _common_claim_amounts])
    return


@app.cell
def _(mo):
    mo.md("""
    **Finding:** a few values (€1,204, €1,128.12, €1,172) each appear thousands of
    times - these look like **standardised payouts**, not organic claim amounts.
    Roughly **37%** of all severity rows sit on just these three lump sums. A pure
    parametric severity model will miss those point masses; a tree / GBM or a mixture
    model handles them more gracefully.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ### 6d - How skewed is claim incidence?

    Two bar charts side by side:

    - **Left:** share of policies with *any* claim vs. none.
    - **Right:** share of policies by claim count (0, 1, 2, 3+).

    This makes the zero-inflation visible at a glance and shows how rare multi-claim
    policies are.
    """)
    return


@app.cell
def _(df, pd, plt, sns):
    _fig, _axes = plt.subplots(1, 2, figsize=(14, 4.5))

    _claim_share = (
        df["HasClaim"].value_counts(normalize=True)
        .rename(index={0: "No claim", 1: "Has claim"})
        .reset_index()
    )
    _claim_share.columns = ["segment", "share"]
    sns.barplot(data=_claim_share, x="segment", y="share", ax=_axes[0], color="#4C78A8")
    _axes[0].set_title("Claim incidence")
    _axes[0].set_ylabel("Share of policies")

    _claim_count_display = (
        df["ClaimNb"]
        .clip(upper=3)
        .replace({3: "3+"})
        .astype(str)
        .value_counts(normalize=True)
        .rename_axis("ClaimNbGroup")
        .reset_index(name="share")
    )
    _claim_count_display["ClaimNbGroup"] = pd.Categorical(
        _claim_count_display["ClaimNbGroup"],
        categories=["0", "1", "2", "3+"],
        ordered=True,
    )
    _claim_count_display = _claim_count_display.sort_values("ClaimNbGroup")
    sns.barplot(
        data=_claim_count_display,
        x="ClaimNbGroup",
        y="share",
        ax=_axes[1],
        color="#F58518",
    )
    _axes[1].set_title("Claim count distribution")
    _axes[1].set_ylabel("Share of policies")

    _fig.tight_layout()
    _fig
    return


@app.cell
def _(mo):
    mo.md("""
    **Finding:** ~95% of policies cluster at "0 counted claims", ~4.7% have exactly 1,
    and multi-claim policies are rare (<0.3%). For modeling, this is one more reason
    to keep the target definition explicit and to use a loss that tolerates many zeros
    rather than pretending the response is approximately Gaussian.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ### 6e - Empirical CDFs of the positive targets (log scale)

    For each target, we plot the empirical CDF of its non-zero values on a log x-axis.
    An ECDF directly answers "what fraction of claim policies have a target value
    below X?" and the log axis makes heavy tails readable. We show:

    1. **Positive frequency** - distribution of `ClaimNb / Exposure` for policies that
       had claims.
    2. **Claim-level severity** - distribution of individual claim amounts.
    3. **Policy-level paid severity** - average paid amount per *positive-loss policy*.
    4. **Positive pure premium** - total losses per exposure year, for policies with
       claims.
    """)
    return


@app.cell
def _(df, plt, sev, sns):
    _fig, _axes = plt.subplots(2, 2, figsize=(15, 9))

    _positive_frequency = df.loc[df["Frequency"] > 0, "Frequency"].dropna()
    sns.ecdfplot(_positive_frequency, ax=_axes[0, 0], color="#54A24B")
    _axes[0, 0].set_xscale("log")
    _axes[0, 0].set_title("Positive frequency ECDF")
    _axes[0, 0].set_xlabel("Frequency (log scale)")
    _axes[0, 0].text(
        0.98,
        0.10,
        f"Zero share: {(df['Frequency'] == 0).mean():.1%}",
        ha="right",
        va="bottom",
        transform=_axes[0, 0].transAxes,
    )

    _claim_amount = sev["ClaimAmount"].dropna()
    sns.ecdfplot(_claim_amount, ax=_axes[0, 1], color="#E45756")
    _axes[0, 1].set_xscale("log")
    _axes[0, 1].set_title("Claim-level severity ECDF")
    _axes[0, 1].set_xlabel("ClaimAmount (log scale)")

    _policy_severity = df.loc[df["HasPositiveClaimAmount"] == 1, "PaidSeverity"].dropna()
    sns.ecdfplot(_policy_severity, ax=_axes[1, 0], color="#72B7B2")
    _axes[1, 0].set_xscale("log")
    _axes[1, 0].set_title("Policy-level paid severity ECDF")
    _axes[1, 0].set_xlabel("PaidSeverity (log scale)")

    _positive_pure_premium = df.loc[df["PurePremium"] > 0, "PurePremium"].dropna()
    sns.ecdfplot(_positive_pure_premium, ax=_axes[1, 1], color="#B279A2")
    _axes[1, 1].set_xscale("log")
    _axes[1, 1].set_title("Positive pure premium ECDF")
    _axes[1, 1].set_xlabel("PurePremium (log scale)")
    _axes[1, 1].text(
        0.98,
        0.10,
        f"Zero-premium share: {(df['PurePremium'] == 0).mean():.1%}",
        ha="right",
        va="bottom",
        transform=_axes[1, 1].transAxes,
    )

    _fig.tight_layout()
    _fig
    return


@app.cell
def _(mo):
    mo.md("""
    **Findings from the ECDFs**

    - **Frequency** on claim policies spans roughly `[0.5, 100]` claims/year. Very
      short exposures (a policy on risk for a few weeks) produce huge annualised
      frequencies - clip or winsorise before using `Frequency` directly.
    - **Claim amounts** span seven orders of magnitude, from a few euros to millions.
      The largest single claim is ~€4M - a single bodily-injury case can swing
      portfolio pure-premium estimates by itself.
    - **Paid severity** shows two visible "bumps" around €1,100–1,200, matching the
      standardised lump-sums we identified earlier.
    - **Pure premium** is the hardest target - zero-inflated and heavy-tailed at once.
      Tweedie loss is built exactly for this shape.

    ### How to use this
    - Consider capping `ClaimAmount` (e.g. at the 99th percentile ~€17k) for robust
      severity fitting, and reporting metrics with and without the cap.
    - Always evaluate with metrics that are robust to tail behaviour (median absolute
      deviation, quantile loss) alongside mean-based metrics.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Step 7 - Numerical features - distributions

    ### What we're doing

    For each numeric feature (`Exposure`, `VehPower`, `VehAge`, `DrivAge`,
    `BonusMalus`, `Density`) we compute a compact distribution summary:
    min/mean/median/max, standard deviation, skewness, and the IQR-based outlier
    share. This tells us which features are symmetric, which are skewed, and which
    have obvious out-of-range values that we might need to winsorise or log-transform.
    """)
    return


@app.cell
def _(df, insurance_numeric_features, mo, pd):
    _rows = []
    for _feature_name in insurance_numeric_features:
        _values = df[_feature_name].dropna()
        _q1 = _values.quantile(0.25)
        _q3 = _values.quantile(0.75)
        _iqr = _q3 - _q1
        _lower = _q1 - 1.5 * _iqr
        _upper = _q3 + 1.5 * _iqr
        _outlier_share = ((_values < _lower) | (_values > _upper)).mean()
        _rows.append(
            {
                "feature": _feature_name,
                "missing_share": df[_feature_name].isna().mean(),
                "mean": _values.mean(),
                "median": _values.median(),
                "std": _values.std(),
                "skewness": _values.skew(),
                "min": _values.min(),
                "max": _values.max(),
                "outlier_share_iqr": _outlier_share,
            }
        )

    numeric_feature_summary = pd.DataFrame(_rows).sort_values("skewness", ascending=False)
    mo.vstack([mo.md("### Numeric feature summary table"), numeric_feature_summary])
    return


@app.cell
def _(mo):
    mo.md("""
    ### Findings - numeric features

    - **`Density` is the most skewed** (skew ≈ 4.65): it ranges from 1 to 27,000 with a
      median of 393. This is population density per km², so rural vs. Paris differs by
      4+ orders of magnitude. **Apply `log1p`** before fitting so the feature sits on
      a more stable scale.
    - **`BonusMalus` is bimodal-ish** (skew ≈ 1.73): 56.7% of policies sit at the floor
      of **50** (best bonus), and a tiny fraction (~1.2%) are above 100 (malus, i.e.
      surcharge). Treat this as an ordinal *and* consider a "is-at-floor" indicator.
    - **`VehAge` and `VehPower`** are moderately right-skewed - typical of vehicle
      fleets where most cars are <10 years old and low-to-mid power.
    - **`DrivAge`** is roughly symmetric around 45 (skew ≈ 0.44) and spans 18–100. It
      also correlates with `BonusMalus` (ρ ≈ −0.48) because older drivers have had
      more years to accumulate bonus.

    ### How to use this
    - Log-transform `Density` (always) and consider a transformed `BonusMalus` if the
      raw scale is too sharp.
    - Don't blindly remove "outliers" detected by IQR - `BonusMalus > 100` flags the
      **riskiest** drivers, which is exactly where the signal lives.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ### 7a - Histograms

    We look at the raw shape of each numeric feature. For features with more than 20
    unique values we crop the x-axis to the 1–99% range so a few extreme points don't
    squash the rest of the distribution visually.
    """)
    return


@app.cell
def _(df, insurance_numeric_features, plt, sns):
    _fig, _axes = plt.subplots(2, 3, figsize=(16, 9))
    for _axis, _feature_name in zip(_axes.flatten(), insurance_numeric_features):
        _values = df[_feature_name].dropna()
        sns.histplot(_values, bins=40, ax=_axis, color="#4C78A8")
        if _values.nunique() > 20:
            _axis.set_xlim(_values.quantile(0.01), _values.quantile(0.99))
        _axis.set_title(_feature_name)

    _fig.suptitle("Numeric feature histograms", y=1.02)
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(mo):
    mo.md("""
    **Finding:** the histograms confirm the summary table - `Exposure` has a visible
    spike near 1.0 (full-year policies) and a long ramp below, `VehAge` and `VehPower`
    skew right, `BonusMalus` looks almost like a single massive spike at 50 with a
    thin right tail, `DrivAge` is broad and mound-shaped, and `Density` is
    essentially exponential.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ### 7b - Boxplots (outliers view)

    Histograms are good for shape; boxplots are good for seeing *extreme points*
    clearly. Use this as a visual check for implausible values (e.g. vehicle age of
    100 years, driver age of 100).
    """)
    return


@app.cell
def _(df, insurance_numeric_features, plt, sns):
    _fig, _axes = plt.subplots(2, 3, figsize=(16, 9))
    for _axis, _feature_name in zip(_axes.flatten(), insurance_numeric_features):
        sns.boxplot(data=df, y=_feature_name, ax=_axis, color="#F58518")
        _axis.set_title(_feature_name)

    _fig.suptitle("Numeric feature boxplots", y=1.02)
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(mo):
    mo.md("""
    **Finding:** `DrivAge = 100` appears in only **3** policies and `VehAge = 100` in
    only **25**. Those values are rare enough to treat cautiously rather than
    literally; they may be sentinel / top-coded values rather than genuine ages of
    100. An indicator feature is safer than hard deletion. `BonusMalus` has many
    points above its box - those are the high-risk malus drivers, not data errors.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ### 7c - Exposure-aware target behaviour per feature bin

    ### What we're doing

    We bin each numeric feature (quantile bins, or domain-driven bins for `VehPower`
    and `BonusMalus`), and inside each bin we compute:

    - **exposure** - total years on risk in that bin (the weight),
    - **frequency** - `total_claims / exposure` (claims per exposure year),
    - **paid severity** - `total_claim_amount / total_paid_claims`,
    - **pure_premium** - `total_claim_amount / exposure`.

    This is the single most important view of the dataset: it tells us whether a
    feature actually carries risk signal, while **respecting exposure**. A
    per-policy average would be biased by short-exposure outliers; this weighted
    view is what an actuary would trust.
    """)
    return


@app.cell
def _(df, np, numeric_target_features, pd):
    _numeric_bin_frames = []
    for _feature_name in numeric_target_features:
        _selected_cols = [
            _feature_name,
            "Exposure",
            "ClaimNb",
            "ClaimCountFromSev",
            "ClaimAmountTotal",
        ]
        _working = df[_selected_cols].dropna().copy()
        if _feature_name == "VehPower":
            _working["feature_bin"] = (
                _working[_feature_name].astype(int).astype(str)
            )
        elif _feature_name == "BonusMalus":
            _bonus_max = int(_working[_feature_name].max()) + 1
            _working["feature_bin"] = pd.cut(
                _working[_feature_name],
                bins=[0, 50, 64, 80, 100, _bonus_max],
                include_lowest=True,
            )
        else:
            _bin_count = min(8, int(_working[_feature_name].nunique()))
            _working["feature_bin"] = pd.qcut(
                _working[_feature_name],
                q=max(_bin_count, 1),
                duplicates="drop",
            )
        _summary = (
            _working.groupby("feature_bin", observed=False)
            .agg(
                policy_count=("Exposure", "size"),
                exposure=("Exposure", "sum"),
                total_claims=("ClaimNb", "sum"),
                total_paid_claims=("ClaimCountFromSev", "sum"),
                total_claim_amount=("ClaimAmountTotal", "sum"),
            )
            .reset_index()
        )
        _summary["frequency"] = _summary["total_claims"] / _summary["exposure"].replace(0, np.nan)
        _summary["severity"] = _summary["total_claim_amount"] / _summary["total_paid_claims"].replace(0, np.nan)
        _summary["pure_premium"] = _summary["total_claim_amount"] / _summary["exposure"].replace(0, np.nan)
        _summary["feature_bin"] = _summary["feature_bin"].astype(str)
        _summary.insert(0, "feature", _feature_name)
        _numeric_bin_frames.append(_summary)

    numeric_bin_summary_all = pd.concat(_numeric_bin_frames, ignore_index=True)
    return (numeric_bin_summary_all,)


@app.cell
def _(mo, numeric_bin_summary_all):
    mo.vstack(
        [
            mo.md("### Exposure-aware target analysis by numeric bins"),
            numeric_bin_summary_all,
        ]
    )
    return


@app.cell
def _(mo):
    mo.md("""
    ### Findings - signal strength per numeric feature

    - **`BonusMalus` is the strongest signal by far.** Frequency rises from ~0.08
      (bonus floor, 50) to ~0.38 in the malus group (>100) - almost **5× higher**.
      Pure premium follows the same arc, moving from ~€210 to ~€805 per exposure year.
      This single feature carries most of the information in the portfolio.
    - **`DrivAge` has a strong young-driver spike.** Young drivers (18–25) have
      exposure-weighted frequency ~0.17 (~1.7× portfolio average) and pure premium
      ~€1,990 (~5× portfolio average). After age 25, frequency drops to ~0.09–0.10
      and stays roughly flat through older ages - no meaningful uptick for drivers
      over 75.
    - **`VehAge` matters modestly** - frequency peaks slightly for 4–7-year-old
      vehicles (~0.10) and declines for older ones; cars over 20 years old have the
      *lowest* frequency (~0.05), likely a selection effect (lower mileage, cautious
      owners).
    - **`VehPower` and `Density`** show weaker monotone trends.

    ### How to use this
    - Ensure `BonusMalus` enters every baseline model - it's the highest-value feature.
    - Encode `DrivAge` nonlinearly (splines, binned target encoding, or a
      tree-based model) so the young-driver bump is captured.
    - Log-transform `Density` to tease out whatever density signal is there.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ### 7d - Visualising the per-bin target behaviour

    Same numbers as the table above, rendered as four columns per feature:

    1. **Exposure volume** - to see where the data mass is. A spike in pure premium in
       a tiny bin is far less trustworthy than a steady signal in a big bin.
    2. **Frequency** - claim rate per exposure year.
    3. **Paid severity** - average euro loss per positive paid claim.
    4. **Pure premium** - frequency × severity, the expected yearly loss.

    Always read these charts *together*: a bin with high severity but tiny exposure
    may just be one unlucky claim.
    """)
    return


@app.cell
def _(numeric_bin_summary_all, numeric_target_features, plt, sns):
    _fig, _axes = plt.subplots(len(numeric_target_features), 4, figsize=(18, 3.6 * len(numeric_target_features)))
    if len(numeric_target_features) == 1:
        _axes = [_axes]

    for _row_idx, _feature_name in enumerate(numeric_target_features):
        _plot_df = numeric_bin_summary_all.loc[numeric_bin_summary_all["feature"] == _feature_name]

        sns.barplot(data=_plot_df, x="feature_bin", y="exposure", ax=_axes[_row_idx][0], color="#4C78A8")
        _axes[_row_idx][0].set_title(f"{_feature_name}: exposure volume")
        _axes[_row_idx][0].tick_params(axis="x", rotation=30)

        sns.barplot(data=_plot_df, x="feature_bin", y="frequency", ax=_axes[_row_idx][1], color="#54A24B")
        _axes[_row_idx][1].set_title(f"{_feature_name}: frequency")
        _axes[_row_idx][1].tick_params(axis="x", rotation=30)

        sns.barplot(data=_plot_df, x="feature_bin", y="severity", ax=_axes[_row_idx][2], color="#E45756")
        _axes[_row_idx][2].set_title(f"{_feature_name}: severity")
        _axes[_row_idx][2].tick_params(axis="x", rotation=30)

        sns.barplot(data=_plot_df, x="feature_bin", y="pure_premium", ax=_axes[_row_idx][3], color="#B279A2")
        _axes[_row_idx][3].set_title(f"{_feature_name}: pure premium")
        _axes[_row_idx][3].tick_params(axis="x", rotation=30)

    _fig.tight_layout()
    _fig
    return


@app.cell
def _(mo):
    mo.md("""
    ## Step 8 - Categorical features

    ### What we're doing

    Four categorical features describe the vehicle and location: `VehBrand`, `VehGas`,
    `Area`, `Region`. We first check their **balance** - how many levels, most / least
    common level, missing share - so we know which ones need careful encoding and
    which have "rare levels" that will need merging or smoothing.
    """)
    return


@app.cell
def _(df, insurance_categorical_features, mo, pd):
    _rows = []
    for _feature_name in insurance_categorical_features:
        _value_counts = df[_feature_name].fillna("Missing").astype(str).value_counts()
        _rows.append(
            {
                "feature": _feature_name,
                "n_categories": _value_counts.shape[0],
                "missing_share": df[_feature_name].isna().mean(),
                "most_common_level": _value_counts.index[0],
                "most_common_share": _value_counts.iloc[0] / len(df),
                "least_common_level": _value_counts.index[-1],
                "least_common_count": _value_counts.iloc[-1],
            }
        )

    categorical_feature_balance = pd.DataFrame(_rows).sort_values("n_categories", ascending=False)
    mo.vstack([mo.md("### Categorical feature balance table"), categorical_feature_balance])
    return


@app.cell
def _(mo):
    mo.md("""
    ### Findings - categorical balance

    - **`Region` (22 levels)** is dominated by `R24` (~24% of policies), with a long
      tail of smaller regions. Some levels have so few policies that their target
      estimates will be noisy - consider **target encoding with smoothing** or
      merging the smallest regions into an "Other" bucket.
    - **`VehBrand` (11 levels)** is dominated by three brands (`B12`, `B1`, `B2`),
      each around 24%. Rare brands still have enough exposure to trust.
    - **`Area` (6 levels, A–F)** is an ordered urban-density category. Treat it as an
      ordinal, not a nominal.
    - **`VehGas` (2 levels, Regular / Diesel)** is nearly balanced. Straight one-hot
      works.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ### 8a - Exposure-aware target per categorical level

    Same weighted aggregation as for numeric features, but now grouped by each
    category's level. All levels are shown. Features with a natural order (`Area`
    A→F) are sorted by that order; the rest are sorted by frequency so the riskiest
    levels appear first.
    """)
    return


@app.cell
def _(df, insurance_categorical_features, np, pd):
    _ordered_levels = {"Area": ["A", "B", "C", "D", "E", "F"]}
    _categorical_frames = []
    for _feature_name in insurance_categorical_features:
        _summary = (
            df.assign(_category=df[_feature_name].fillna("Missing").astype(str))
            .groupby("_category", observed=False)
            .agg(
                policy_count=("IDpol", "count"),
                exposure=("Exposure", "sum"),
                total_claims=("ClaimNb", "sum"),
                total_paid_claims=("ClaimCountFromSev", "sum"),
                total_claim_amount=("ClaimAmountTotal", "sum"),
            )
            .reset_index()
            .rename(columns={"_category": "level"})
        )
        _summary["exposure_share"] = _summary["exposure"] / _summary["exposure"].sum()
        _summary["frequency"] = _summary["total_claims"] / _summary["exposure"].replace(0, np.nan)
        _summary["severity"] = _summary["total_claim_amount"] / _summary["total_paid_claims"].replace(0, np.nan)
        _summary["pure_premium"] = _summary["total_claim_amount"] / _summary["exposure"].replace(0, np.nan)
        if _feature_name in _ordered_levels:
            _order = _ordered_levels[_feature_name]
            _summary = _summary.set_index("level").reindex(_order).reset_index()
        else:
            _summary = _summary.sort_values("frequency", ascending=False)
        _summary.insert(0, "feature", _feature_name)
        _categorical_frames.append(_summary)

    categorical_target_summary_all = pd.concat(_categorical_frames, ignore_index=True)
    return (categorical_target_summary_all,)


@app.cell
def _(categorical_target_summary_all, mo):
    mo.vstack(
        [
            mo.md("### Exposure-aware target analysis by categorical level"),
            categorical_target_summary_all,
        ]
    )
    return


@app.cell
def _(mo):
    mo.md("""
    ### Findings - where does categorical signal live?

    - **`Area` has a clean ordinal signal**: frequency rises steadily from `A` (rural,
      ~0.082) to `F` (dense urban, ~0.139) - about **1.7× more claims per exposure
      year** in the densest areas. Pure premium is a bit noisier on top of that.
    - **`VehGas`** shows Diesel vs Regular have nearly identical frequency (~0.098 vs
      ~0.104) and similar severity. This feature is weak on its own but may interact
      with vehicle age.
    - **`Region`** carries real signal - frequency varies from ~0.075 to ~0.14 across
      regions (1.9× spread), and pure premium ranges even more widely (~€77 to ~€399)
      due to severity differences between regions. The effect is smaller than
      `BonusMalus` or `DrivAge` but meaningful.
    - **`VehBrand`** has a similar frequency spread to `Region` (0.073–0.137, 1.9×),
      driven largely by `B12` (the biggest brand, 24% of policies) having notably
      higher frequency than `B1` and `B2`. It is not the weakest categorical -
      `VehGas` is (1.1× range on both frequency and pure premium).

    ### How to use this
    - Treat `Area` as **ordinal** (map A=0…F=5) so the model can preserve the monotone
      urban-density signal.
    - **Target-encode** `Region` (and optionally `VehBrand`) with a credibility
      adjustment (e.g. empirical Bayes smoothing toward the portfolio mean) so rare
      levels don't overfit.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ### 8b - Visualising categorical effects

    For each categorical feature we plot exposure, frequency, severity, and pure
    premium per level. Look for **wide spread in frequency** across levels - that's
    where the signal is. A categorical feature whose levels all show the same
    frequency is just a label, not a risk driver.
    """)
    return


@app.cell
def _(
    categorical_target_summary_all,
    insurance_categorical_features,
    plt,
    sns,
):
    _fig, _axes = plt.subplots(len(insurance_categorical_features), 4, figsize=(18, 3.8 * len(insurance_categorical_features)))
    if len(insurance_categorical_features) == 1:
        _axes = [_axes]

    for _row_idx, _feature_name in enumerate(insurance_categorical_features):
        _plot_df = categorical_target_summary_all.loc[
            categorical_target_summary_all["feature"] == _feature_name
        ]

        sns.barplot(data=_plot_df, y="level", x="exposure", ax=_axes[_row_idx][0], color="#4C78A8")
        _axes[_row_idx][0].set_title(f"{_feature_name}: exposure volume")

        sns.barplot(data=_plot_df, y="level", x="frequency", ax=_axes[_row_idx][1], color="#54A24B")
        _axes[_row_idx][1].set_title(f"{_feature_name}: frequency")

        sns.barplot(data=_plot_df, y="level", x="severity", ax=_axes[_row_idx][2], color="#E45756")
        _axes[_row_idx][2].set_title(f"{_feature_name}: severity")

        sns.barplot(data=_plot_df, y="level", x="pure_premium", ax=_axes[_row_idx][3], color="#B279A2")
        _axes[_row_idx][3].set_title(f"{_feature_name}: pure premium")

    _fig.tight_layout()
    _fig
    return


@app.cell
def _(mo):
    mo.md("""
    **Finding:** the clearest categorical effect in the plots is `Area` (monotone
    increase in frequency and pure premium from A to F) and then `Region` (a few
    regions stand out markedly higher than the rest). `VehGas` and `VehBrand` show
    small, noisy differences.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Step 9 - Feature-to-target relationship ranking

    ### What we're doing

    To rank the numeric features by how much they actually "move" the targets, we
    compute:

    - **`frequency_range`** - (max − min) frequency across bins of this feature.
    - **`pure_premium_range`** - (max − min) pure premium across bins.
    - **`max_bin_exposure_share`** - the largest bin's share of total exposure, to
      flag features where the range is driven by a tiny bin rather than a real trend.

    The bigger the ranges (conditional on healthy exposure everywhere), the more
    signal the feature carries.
    """)
    return


@app.cell
def _(df, mo, numeric_target_features, pd):
    _relationship_rows = []
    for _feature_name in numeric_target_features:
        _selected_cols = [_feature_name, "Exposure", "ClaimNb", "ClaimAmountTotal"]
        _working = df[_selected_cols].dropna().copy()
        if _feature_name == "VehPower":
            _working["feature_bin"] = _working[_feature_name].astype(int).astype(str)
        elif _feature_name == "BonusMalus":
            _bonus_max = int(_working[_feature_name].max()) + 1
            _working["feature_bin"] = pd.cut(
                _working[_feature_name],
                bins=[0, 50, 64, 80, 100, _bonus_max],
                include_lowest=True,
            )
        else:
            _working["feature_bin"] = pd.qcut(_working[_feature_name], q=8, duplicates="drop")
        _summary = (
            _working.groupby("feature_bin", observed=False)
            .agg(
                exposure=("Exposure", "sum"),
                total_claims=("ClaimNb", "sum"),
                total_claim_amount=("ClaimAmountTotal", "sum"),
            )
            .reset_index()
        )
        _summary["frequency"] = _summary["total_claims"] / _summary["exposure"]
        _summary["pure_premium"] = _summary["total_claim_amount"] / _summary["exposure"]
        _relationship_rows.append(
            {
                "feature": _feature_name,
                "frequency_range": _summary["frequency"].max() - _summary["frequency"].min(),
                "pure_premium_range": _summary["pure_premium"].max() - _summary["pure_premium"].min(),
                "max_bin_exposure_share": _summary["exposure"].max() / _summary["exposure"].sum(),
            }
        )

    _feature_target_signal = pd.DataFrame(_relationship_rows).sort_values(
        ["pure_premium_range", "frequency_range"], ascending=False
    )
    mo.vstack([mo.md("### Per-feature target range table"), _feature_target_signal])
    return


@app.cell
def _(mo):
    mo.md("""
    ### Findings - feature ranking

    The ranking matches our per-bin observations:

    1. **`BonusMalus`** - largest swing in both frequency and pure premium; this is the
       feature to beat.
    2. **`DrivAge`** - clear young-driver bump, second-highest pure-premium range.
    3. **`VehAge`** - modest but real effect.
    4. **`VehPower`** and **`Density`** - weaker signals.

    ### How to use this
    - Make sure `BonusMalus`, `DrivAge`, and `Area` are in the model; that handful of
      features usually carries most of the lift.
    - The ranking is on *univariate* signal. Interactions (`DrivAge × BonusMalus`,
      `Area × Density`) may still be important - tree models can absorb these
      automatically.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Step 10 - Linear correlation heatmap

    ### What we're doing

    Finally, a Pearson correlation heatmap between numeric features and targets. Two
    honest caveats before we read it:

    1. Pearson correlation only detects **linear** relationships. A strong
       bathtub-shaped signal (like `DrivAge`) will show up as ≈0 here even though the
       per-bin view earlier showed a clear effect.
    2. Per-policy targets are extremely zero-inflated and heavy-tailed, so raw
       correlations with them are tiny even for the strongest features - **don't use
       this heatmap to rank feature importance**. Use the per-bin view above instead.

    The heatmap is still useful for catching **feature–feature** collinearity, even
    though the final model is nonlinear.
    """)
    return


@app.cell
def _(df, plt, sns):
    _corr_columns = [
        "VehPower",
        "VehAge",
        "DrivAge",
        "BonusMalus",
        "Density",
        "ClaimNb",
        "Frequency",
        "PaidSeverity",
        "PurePremium",
    ]
    _corr = df[_corr_columns].corr(numeric_only=True)

    _fig, _ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        _corr,
        cmap="coolwarm",
        center=0,
        annot=True,
        fmt=".2f",
        square=True,
        ax=_ax,
    )
    _ax.set_title("Numeric feature and target correlation heatmap")
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(mo):
    mo.md("""
    ### Findings - correlations

    - **`BonusMalus` ↔ `DrivAge`: ρ ≈ −0.48.** Older drivers tend to have had more
      years to earn bonus - this is the one meaningful collinearity in the feature
      block. For the tree model this is not a problem, but it is still useful context
      when interpreting importance.
    - **`PaidSeverity` ↔ `PurePremium`: ρ ≈ 0.69.** Expected, since high-loss policies
      combine positive paid amounts with high annualised loss.
    - All feature-to-target Pearson correlations are **near zero**. Again, this is a
      property of zero-inflation on per-policy targets, not a statement about
      feature usefulness. Read the exposure-weighted per-bin charts for that.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Step 11 - Data limitations and assumptions

    Before the concluding take-aways, here is a single, self-contained section
    stating what we know about the data's limits and the conventions we adopt.

    ### What the two source tables actually are

    - **`freMTPL2freq`** - one row per policy, with the authoritative count of claim
      *events* observed during `Exposure`. `ClaimNb` is the policyholder-side event
      count.
    - **`freMTPL2sev`** - one row per *positive booked claim amount*, described in
      the dataset manual as "the cost of the claim, **seen as at a recent date**".
      In other words, it is a **valuation snapshot**, not a one-to-one incident log.

    ### Why counts and amounts don't perfectly align

    About **27% of claim-bearing policies** have `ClaimNb > 0` but no corresponding
    positive row in the severity snapshot. This is a known, documented property of
    the dataset, not a join error. Plausible reasons include:

    - Claims settled at **zero booked cost** under the French IRSA-IDA convention
      (no-fault bilateral recourse mechanism with fixed conventional amounts).
    - Claims still developing / unpaid at the snapshot date.
    - Claims excluded from the amount extract for other accounting reasons.

    Scikit-learn's official freMTPL tutorial flags the same issue and resolves it by
    forcing `ClaimNb = 0` whenever `ClaimAmount = 0` "so that frequency and severity
    are more consistent".

    ### Conventions adopted in this notebook

    - **`ClaimNb`** - kept as the authoritative frequency target. Even when the final
      model is trained on pure premium, this remains the right count field for
      frequency-aware diagnostics.
    - **`ClaimNb_consistent`** - derived column: zero whenever `ClaimAmountTotal = 0`.
      Matches the scikit-learn convention. Use this when the downstream model needs
      frequency and severity to tell the same story when you want the count target to
      align with positive payouts.
    - **`PaidSeverity`** - defined as `ClaimAmountTotal / ClaimCountFromSev`, and only
      interpreted on policies with `ClaimAmountTotal > 0`.
    - **Pure premium** - two defensible options: (a) fit the raw joined
      `PurePremium`, treating zero-cost claims as legitimate zeros at the valuation
      date; or (b) apply the consistency rule first and then model. Pick one and
      state which.

    ### Other limitations worth disclosing

    - `DrivAge = 100` appears in only **3** policies and `VehAge = 100` in **25**.
      Those values are rare enough to treat as suspicious / possibly top-coded rather
      than literal. An indicator is safer than dropping the rows.
    - A handful of euro amounts (€1,204, €1,128.12, €1,172) appear thousands of
      times each and together account for **~37% of all severity rows**. These are
      standardised / conventional payouts and will not look smooth under a
      parametric severity distribution.
    - Policies with `Exposure` very close to zero inflate the raw `Frequency` target
      (annualisation blow-up). Consider a minimum exposure threshold or working more
      with counts than annualised rates in diagnostics.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Overall takeaways for modeling

    1. **Use exposure everywhere.** Whether you're looking at frequency, severity, or
       pure premium, keep exposure in the metric and in the training weights.
    2. **Expect extreme skew.** Use an objective that tolerates many zeros and a long
       right tail instead of plain Gaussian MSE.
    3. **Pick a count / amount consistency rule upfront.** The two source tables
       come from different accounting views (see Section 7). For frequency, use
       `ClaimNb` as-is; for severity, use `ClaimCountFromSev` on the positive-loss
       subset; for pure premium, either train on the raw joined target or use the
       `ClaimNb_consistent` convention - document which.
    4. **Let the tree model absorb the nonlinear structure.** `BonusMalus`, `DrivAge`,
       `Area`, `Density`, and the geographic fields carry the main signal and justify
       a nonlinear learner.
    5. **Treat the `= 100` age values as suspicious, not as established missing codes.**
       They are very rare (3 driver ages, 25 vehicle ages), so an indicator is safer
       than a strong recode.
    6. **Mind the standardised payouts.** Several euro amounts (€1,204, €1,128.12,
       €1,172) appear thousands of times and together make up ~37% of claim rows.
       Smooth parametric severity models will miss them; GBMs tolerate them better.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Step 12 - XGBoost pure premium model

    ### What we're doing

    We fit a single XGBoost model to predict **`PurePremium`** - expected euro loss per
    year of exposure. The target is still **zero-inflated and heavy-tailed**, but the
    EDA showed clear nonlinear effects (`DrivAge`), geographic interactions
    (`Area` / `Density` / `Region`), and discrete payout spikes that a simple linear
    model would smooth away.

    ### Shared evaluation protocol

    The model is evaluated on **all policies** using 5-fold stratified CV, with
    `HasPositiveClaimAmount` used only as the **stratifier** so the ~3.68% paid-loss
    rate stays stable across folds. This is important: Tweedie training keeps the zero
    outcomes. We report out-of-fold (OOF) Tweedie deviance, RMSE, MAE, and portfolio
    calibration ratio (`predicted / actual` total loss), always weighted by
    `Exposure`.
    """)
    return


@app.cell
def _():
    import xgboost as xgb
    from sklearn.base import clone
    from sklearn.compose import ColumnTransformer
    from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_tweedie_deviance
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer, OrdinalEncoder, TargetEncoder

    return (
        ColumnTransformer,
        FunctionTransformer,
        OrdinalEncoder,
        Pipeline,
        StratifiedKFold,
        TargetEncoder,
        clone,
        mean_absolute_error,
        mean_squared_error,
        mean_tweedie_deviance,
        xgb,
    )


@app.cell
def _(mo):
    mo.md("""
    ### Shared feature preparation

    The modeling frame below feeds the XGBoost pipeline. Based on the EDA findings, we
    apply the following transformations before fitting:

    | Feature | Treatment | Reason |
    |---|---|---|
    | `BonusMalus` | as-is | strongest signal; already on a sensible numeric scale |
    | `DrivAge`, `VehAge` | keep + binary indicator | value 100 is suspiciously rare (3 driver ages, 25 vehicle ages), so we keep the raw value and add `DrivAge_is_unknown` / `VehAge_is_unknown` flags instead of hard-coding a stronger assumption |
    | `VehPower` | as-is | integer; tree model handles natively |
    | `Density` | log₁₊(x) | skewness 4.65, range 1–27,000; log tames the scale |
    | `Area` | ordinal A=0…F=5 | urban-density category with a monotone frequency signal - preserve the order |
    | `VehGas` | ordinal Regular=0, Diesel=1 | binary |
    | `Region` | target encoding (smoothed) | 22 levels with real frequency variation; smoothing prevents rare-level overfit |
    | `VehBrand` | target encoding (smoothed) | 11 levels; B12 noticeably higher risk than B1/B2 |

    `TargetEncoder` is fitted on the training fold only inside each CV split, so there
    is no leakage.
    """)
    return


@app.cell
def _(df, np):
    _base_cols = [
        "BonusMalus", "DrivAge", "VehAge", "VehPower",
        "Density", "Area", "VehGas", "Region", "VehBrand",
    ]
    _md = df[
        _base_cols
        + [
            "PurePremium",
            "Exposure",
            "HasClaim",
            "HasPositiveClaimAmount",
            "ClaimNb_consistent",
            "ClaimCountFromSev",
            "PaidSeverity",
        ]
    ].copy()
    _md["DrivAge_is_unknown"] = (_md["DrivAge"] == 100).astype(int)
    _md["VehAge_is_unknown"]  = (_md["VehAge"]  == 100).astype(int)
    _md = _md.reset_index(drop=True)

    _feature_cols = _base_cols + ["DrivAge_is_unknown", "VehAge_is_unknown"]
    X = _md[_feature_cols]
    y = _md["PurePremium"]
    w = _md["Exposure"]
    strat = _md["HasPositiveClaimAmount"]
    has_claim = _md["HasClaim"]
    return X, has_claim, strat, w, y


@app.cell
def _(StratifiedKFold, X, strat):
    cv_splits = list(
        StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X, strat)
    )
    return (cv_splits,)

@app.cell
def _(mo):
    mo.md("""
    ### Why XGBoost?

    `PurePremium` is still **zero-inflated and heavy-tailed**, but the EDA also showed
    nonlinear effects (`DrivAge`), geographic interactions (`Area` / `Density` /
    `Region`), and discrete payout spikes that a purely linear model would smooth
    away.
    """)
    return


@app.cell
def _(xgb):
    import subprocess

    _build_info = xgb.build_info()
    _cuda_flag = str(_build_info.get("USE_CUDA", "")).upper()
    _xgb_has_cuda = _cuda_flag not in {"", "0", "OFF", "FALSE", "NONE"}

    try:
        _nvidia_smi = subprocess.run(
            ["nvidia-smi", "-L"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        _gpu_visible = (
            _nvidia_smi.returncode == 0 and bool(_nvidia_smi.stdout.strip())
        )
    except Exception:
        _gpu_visible = False

    xgb_device = "cuda" if (_xgb_has_cuda and _gpu_visible) else "cpu"
    if xgb_device == "cuda":
        xgb_device_note = (
            "XGBoost was built with CUDA support and `nvidia-smi` found a visible GPU, "
            "so training will use `cuda`."
        )
    elif _xgb_has_cuda:
        xgb_device_note = (
            "XGBoost has CUDA support, but no visible GPU was detected, so training will "
            "fall back to `cpu`."
        )
    else:
        xgb_device_note = (
            "This XGBoost build does not expose CUDA support, so training will use `cpu`."
        )
    return xgb_device, xgb_device_note


@app.cell
def _(mo, xgb_device, xgb_device_note):
    mo.md(f"""
    ### Model pipeline

    The sklearn `Pipeline` chains preprocessing and XGBoost so that `TargetEncoder` is
    always fitted on training data only - preventing leakage even inside CV folds.

    | XGBoost parameter | Value | Reason |
    |---|---|---|
    | `objective` | `reg:tweedie` | Tweedie loss for zero-inflated, heavy-tailed pure premium |
    | `tweedie_variance_power` | 1.5 | middle-of-the-range variance power within the Tweedie family |
    | `min_child_weight` | 50 | minimum exposure weight per leaf - prevents splits on tiny groups |
    | `max_depth` | 5 | moderate depth; deep trees overfit the heavy tail |
    | `subsample / colsample_bytree` | 0.8 | stochastic subsampling for regularisation |
    | `n_estimators` | 1000, `learning_rate` 0.05 | upper bound; early stopping picks the actual count |
    | `early_stopping_rounds` | 50 | stop if the validation Tweedie deviance hasn't improved for 50 rounds |
    | `device` | `{xgb_device}` | checked at runtime; uses GPU when available and falls back otherwise |

    {xgb_device_note}
    """)
    return


@app.cell
def _(
    ColumnTransformer,
    FunctionTransformer,
    OrdinalEncoder,
    Pipeline,
    TargetEncoder,
    np,
    xgb_device,
    xgb,
):
    _preprocessor = ColumnTransformer(
        [
            ("num",  "passthrough",
             [
                 "BonusMalus",
                 "DrivAge",
                 "VehAge",
                 "VehPower",
                 "DrivAge_is_unknown",
                 "VehAge_is_unknown",
             ]),
            ("log",  FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
             ["Density"]),
            ("area", OrdinalEncoder(
                 categories=[["A", "B", "C", "D", "E", "F"]],
                 handle_unknown="use_encoded_value", unknown_value=np.nan),
             ["Area"]),
            ("gas",  OrdinalEncoder(
                 categories=[["Regular", "Diesel"]],
                 handle_unknown="use_encoded_value", unknown_value=np.nan),
             ["VehGas"]),
            ("te",   TargetEncoder(smooth="auto", target_type="continuous"),
             ["Region", "VehBrand"]),
        ],
        remainder="drop",
    )
    _xgb_reg = xgb.XGBRegressor(
        objective="reg:tweedie",
        tweedie_variance_power=1.5,
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=5,
        min_child_weight=50,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        early_stopping_rounds=50,
        random_state=42,
        device=xgb_device,
    )
    pipeline = Pipeline([("prep", _preprocessor), ("model", _xgb_reg)])
    return (pipeline,)


@app.cell
def _(
    X,
    clone,
    cv_splits,
    mean_absolute_error,
    mean_squared_error,
    mean_tweedie_deviance,
    mo,
    np,
    pd,
    pipeline,
    w,
    y,
):
    _cv_rows = []
    _fitted_models = []
    _validation_indices = []
    _oof = np.zeros(len(y))

    for _fold_i, (_tr_idx, _va_idx) in enumerate(cv_splits, start=1):
        _pipe = clone(pipeline)
        _prep  = _pipe.named_steps["prep"]
        _model = _pipe.named_steps["model"]

        # Fit preprocessor on training fold only, then transform both splits.
        # eval_set must be pre-transformed because it goes directly to XGBoost,
        # bypassing the pipeline preprocessor.
        _X_tr_t = _prep.fit_transform(X.iloc[_tr_idx], y.iloc[_tr_idx])
        _X_va_t = _prep.transform(X.iloc[_va_idx])

        _model.fit(
            _X_tr_t, y.iloc[_tr_idx],
            sample_weight=w.iloc[_tr_idx],
            eval_set=[(_X_va_t, y.iloc[_va_idx])],
            sample_weight_eval_set=[w.iloc[_va_idx]],
            verbose=False,
        )

        _pred = _model.predict(_X_va_t)
        _oof[_va_idx] = _pred
        _cv_rows.append({
            "fold": _fold_i,
            "best_iteration": _model.best_iteration,
            "tweedie_deviance": mean_tweedie_deviance(
                y.iloc[_va_idx], _pred, power=1.5, sample_weight=w.iloc[_va_idx]
            ),
            "rmse (€)": np.sqrt(mean_squared_error(
                y.iloc[_va_idx], _pred, sample_weight=w.iloc[_va_idx]
            )),
            "mae (€)": mean_absolute_error(
                y.iloc[_va_idx], _pred, sample_weight=w.iloc[_va_idx]
            ),
        })
        _fitted_models.append(_pipe)
        _validation_indices.append(_va_idx)

    _cv_df = pd.DataFrame(_cv_rows)
    _mean_row = {
        "fold": "mean",
        **_cv_df.drop(columns="fold").mean(numeric_only=True).to_dict(),
    }
    _cv_df = pd.concat([_cv_df, pd.DataFrame([_mean_row])], ignore_index=True)

    fitted_models = _fitted_models
    oof_preds = _oof
    cv_results_df = _cv_df
    validation_indices = _validation_indices

    mo.vstack([mo.md("### 5-fold stratified CV results"), cv_results_df])
    return cv_results_df, fitted_models, oof_preds, validation_indices


@app.cell
def _(mo):
    mo.md("""
    ### Feature importance

    Two complementary views on which features matter:

    - **Gain importance** (left) - how much the Tweedie loss decreases on average when
      this feature is used in a split, averaged across all 5 fitted folds. Fast to
      compute but can be inflated for features that appear in many splits even if each
      contributes little.
    - **Mean |SHAP|** (right) - average absolute SHAP contribution across sampled
      validation slices from all 5 folds. This is genuinely OOF-style: every SHAP value
      comes from a fold model applied to rows it did not train on.

    Where the two measures disagree, SHAP is the more trustworthy signal.
    """)
    return


@app.cell
def _(X, fitted_models, np, pd, plt, validation_indices, xgb):
    _feat_names = [
        _name.split("__", 1)[1]
        for _name in fitted_models[0].named_steps["prep"].get_feature_names_out()
    ]

    # Average gain importance across all CV folds.
    _gain_all = np.mean(
        [_model.named_steps["model"].feature_importances_ for _model in fitted_models],
        axis=0,
    )
    _gain = pd.Series(_gain_all, index=_feat_names).sort_values()

    # SHAP on sampled validation slices from every fold. This keeps the analysis
    # OOF-style instead of reusing training rows or a single fold.
    _rng = np.random.default_rng(42)
    _shap_blocks = []
    _feature_blocks = []
    for _pipe, _va_idx in zip(fitted_models, validation_indices):
        _prep = _pipe.named_steps["prep"]
        _model = _pipe.named_steps["model"]
        _sample_idx = (
            _va_idx
            if len(_va_idx) <= 1000
            else np.sort(_rng.choice(_va_idx, size=1000, replace=False))
        )
        _X_va_t = _prep.transform(X.iloc[_sample_idx])
        _dmat = xgb.DMatrix(_X_va_t, feature_names=_feat_names)
        _shap_raw = _model.get_booster().predict(_dmat, pred_contribs=True)
        _shap_blocks.append(_shap_raw[:, :-1])
        _feature_blocks.append(np.asarray(_X_va_t))

    _shap_vals = np.vstack(_shap_blocks)
    _X_t_arr = np.vstack(_feature_blocks)
    _mean_abs = np.abs(_shap_vals).mean(axis=0)
    _feat_order = _mean_abs.argsort()
    _n_feat = len(_feat_names)

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(16, 7))

    _gain.plot.barh(ax=_ax1, color="#4C78A8")
    _ax1.set_title("Feature importance - gain (avg across 5 folds)")
    _ax1.set_xlabel("Mean gain per split")
    _ax1.set_ylabel("")

    _cmap = plt.cm.RdBu_r
    for _rank, _fi in enumerate(_feat_order):
        _sv = _shap_vals[:, _fi]
        _fv = _X_t_arr[:, _fi].astype(float)
        _lo, _hi = np.nanpercentile(_fv, 1), np.nanpercentile(_fv, 99)
        _fv_norm = np.clip((_fv - _lo) / (_hi - _lo + 1e-9), 0, 1)
        _y = _rank + _rng.uniform(-0.35, 0.35, len(_sv))
        _ax2.scatter(
            _sv,
            _y,
            c=_fv_norm,
            cmap=_cmap,
            alpha=0.35,
            s=4,
            rasterized=True,
            vmin=0,
            vmax=1,
        )

    _ax2.set_yticks(range(_n_feat))
    _ax2.set_yticklabels([_feat_names[_i] for _i in _feat_order])
    _ax2.axvline(0, color="black", lw=0.8, ls="--")
    _ax2.set_title(f"SHAP beeswarm - validation sample (n = {len(_shap_vals):,})")
    _ax2.set_xlabel("SHAP value  (← lowers premium   raises premium →)")
    _ax2.set_ylabel("")

    _sm = plt.cm.ScalarMappable(cmap=_cmap, norm=plt.Normalize(0, 1))
    _sm.set_array([])
    _cb = _fig.colorbar(_sm, ax=_ax2, fraction=0.025, pad=0.02)
    _cb.set_ticks([0, 1])
    _cb.set_ticklabels(["low", "high"])
    _cb.set_label("Feature value")

    _fig.tight_layout()
    shap_importance = pd.Series(_mean_abs, index=_feat_names).sort_values(ascending=False)
    gain_importance = _gain.sort_values(ascending=False)
    _fig
    return gain_importance, shap_importance


@app.cell
def _(mo):
    mo.md("""
    ### Lift chart

    The lift chart answers: **does the model correctly rank policies by risk?**

    All policies are sorted by their OOF predicted pure premium and split into
    **10 equal-exposure deciles** (D1 = lowest predicted risk, D10 = highest). For each
    decile we compare the exposure-weighted mean actual and predicted pure premium.

    A well-calibrated model produces bars that:
    1. **Climb left to right** - correct risk ordering.
    2. **Match closely** between predicted (blue) and actual (orange) - correct scale,
       not just correct ranking.

    The **Gini coefficient** summarises the model's ability to separate low-risk from
    high-risk policies (0 = random, 1 = perfect ranking).
    """)
    return


@app.cell
def _(np, oof_preds, pd, plt, w, y):
    _lift_df = pd.DataFrame({
        "actual":   y.values,
        "pred":     oof_preds,
        "exposure": w.values,
    }).sort_values("pred").reset_index(drop=True)

    _lift_df["cum_exp"] = _lift_df["exposure"].cumsum()
    _total_exp = _lift_df["exposure"].sum()
    _lift_df["decile"] = pd.cut(
        _lift_df["cum_exp"],
        bins=np.linspace(0, _total_exp, 11),
        labels=range(1, 11),
        include_lowest=True,
    )

    _summary = (
        _lift_df.groupby("decile", observed=True)
        .apply(
            lambda d: pd.Series({
                "Predicted PP": (d["pred"] * d["exposure"]).sum() / d["exposure"].sum(),
                "Actual PP":    (d["actual"] * d["exposure"]).sum() / d["exposure"].sum(),
            }),
            include_groups=False,
        )
        .reset_index()
    )

    # Lorenz-curve Gini over exposure
    # Sort ascending: low-risk first → Lorenz curve bows below diagonal → use 1 - 2*area
    _order    = np.argsort(oof_preds)
    _cum_loss = np.cumsum((y.values * w.values)[_order])
    _cum_loss = _cum_loss / _cum_loss[-1]
    _cum_exp  = np.cumsum(w.values[_order])
    _cum_exp  = _cum_exp / _cum_exp[-1]
    _gini     = round(1 - 2 * float(np.trapezoid(_cum_loss, _cum_exp)), 4)

    _bw  = 0.35
    _x   = np.arange(10)
    _fig, _ax = plt.subplots(figsize=(11, 5))
    _ax.bar(_x - _bw / 2, _summary["Predicted PP"], _bw, label="Predicted", color="#4C78A8")
    _ax.bar(_x + _bw / 2, _summary["Actual PP"],    _bw, label="Actual",    color="#F58518", alpha=0.85)
    _ax.set_xticks(_x)
    _ax.set_xticklabels([f"D{i}" for i in range(1, 11)])
    _ax.set_xlabel("Risk decile  (D1 = lowest predicted pure premium, D10 = highest)")
    _ax.set_ylabel("Exposure-weighted mean pure premium (€)")
    _ax.set_title(f"Lift chart - OOF predictions vs actuals   |   Gini = {_gini:.3f}")
    _ax.legend()
    _fig.tight_layout()
    lift_summary_df = _summary
    lift_gini = _gini
    _fig
    return lift_gini, lift_summary_df


@app.cell
def _(mo):
    mo.md("""
    ### Findings and interpretation

    #### Dataset context
    The portfolio contains **678,013 policies** and **358,499.4 exposure-years**. The target is
    extremely sparse: **5.02%** of policies have at least one counted claim event, but only
    **3.68%** have a positive paid loss. That difference is not cosmetic. It explains why the
    exposure-weighted mean pure premium is **EUR 167.11** while the unweighted median remains
    **EUR 0.00**, and it reinforces the earlier point that counted claims and positive paid losses
    are not interchangeable targets in this dataset.

    #### Cross-validation performance
    The XGBoost Tweedie model shows **stable deviance but unstable euro-scale error**, which is what
    you would expect in a heavy-tailed insurance portfolio. Out-of-fold Tweedie deviance is
    **79.53**, and four of the five folds sit in a fairly tight band around **76.5-80.7**. The
    clear exception is fold 4 at **87.00**, which is also where RMSE explodes to **EUR 32,888**
    while the other folds remain far lower. That pattern says the model is not generally
    overfitting, but it is still vulnerable to how a few very large losses are distributed across
    folds. The overall **MAE of EUR 282.67** is the more stable operational error measure here;
    **RMSE of EUR 16,663** is dominated by the extreme tail.

    Early stopping also varies meaningfully, from **46** to **160** trees with a mean of about
    **89**. That is another sign that the data-generating process is not equally difficult across
    folds: some validation splits plateau quickly, while others need materially more boosting rounds
    because the tail structure is harder to fit.

    #### Risk ranking
    The model has **real but incomplete ranking power**. The exposure-weighted Gini is **0.389**,
    which is meaningful discrimination for a single-stage pure-premium model on a portfolio where
    most policies have zero observed loss. The lift table supports that reading: actual pure premium
    rises from **EUR 67.83** in the lowest predicted-risk decile to **EUR 613.42** in the highest,
    roughly a **9x** spread in observed risk. So the model is not just learning the mean; it is
    identifying materially riskier slices of the portfolio.

    At the same time, the predicted spread is much flatter than the realised spread. The top decile
    is predicted at **EUR 335.96** but realises **EUR 613.42**, which means the model captures the
    ordering better than the absolute severity of the tail.

    #### Portfolio calibration
    Calibration is the clearest weakness. The OOF predictions sum to **EUR 47.6M** against
    **EUR 59.9M** observed, for a portfolio calibration ratio of **0.795**. In plain terms, the
    model underpredicts total loss by about **20%**.

    That miss is not uniform. The middle of the portfolio is reasonably calibrated: deciles 4-9 sit
    mostly near parity, with the sixth decile almost exact at **0.99 pred/actual**. The real
    failure sits in the top risk bucket, where **pred/actual falls to 0.55**. So the model knows
    which policies are riskiest, but it still prices the highest-risk slice materially too low. For
    pricing use, this is more important than the aggregate Gini result.

    #### Feature importance - what drives premiums
    The importance rankings are coherent and match the EDA. **`BonusMalus`** dominates both SHAP and
    gain, which is exactly what you would expect in motor insurance: prior claims history is the
    strongest single pricing signal in the table. **`DrivAge`**, **`Density`**, and **`VehAge`**
    form the second tier, again consistent with the earlier exposure-aware plots.

    The most interesting discrepancy is **`VehBrand`**. It ranks relatively modestly by gain but
    much higher by SHAP, which is plausible here because target encoding compresses brand-level risk
    into one numeric feature: the model may not split on it very often, but when it does, the effect
    on prediction can still be large. By contrast, **`Area`** sits near the bottom in both views,
    suggesting much of its signal is already absorbed by **`Density`** and **`Region`**. The two
    sentinel indicators for age=100 are effectively zero in both importance views, which supports the
    conclusion that these rare coded values do not matter at portfolio level even though keeping the
    indicators was still the right defensive preprocessing choice.

    #### Limitations and next steps
    - **Calibration**: the main practical issue is underprediction in the top decile, so a post-hoc calibration layer or scaling step is still warranted before using these outputs for pricing.
    - **Tail robustness**: the extreme-loss tail and the large mass on standardised payout amounts still make the pure-premium target hard to fit with a single-stage learner.
    - **Hyperparameters**: the current setup is a credible first XGBoost model, not a tuned endpoint. `tweedie_variance_power`, depth, child weight, and the learning-rate / tree-count trade-off still deserve a proper search.
    """)
    return


@app.cell
def _(
    cv_results_df,
    fitted_models,
    gain_importance,
    has_claim,
    lift_summary_df,
    mean_absolute_error,
    mean_squared_error,
    mean_tweedie_deviance,
    mo,
    np,
    oof_preds,
    pd,
    shap_importance,
    w,
    y,
):
    # ── Per-fold table ──────────────────────────────────────────────────────────
    _fold_df = cv_results_df.copy()

    # ── Overall OOF metrics (full dataset at once, not fold-averaged) ──────────
    _oof_tweedie = mean_tweedie_deviance(y, oof_preds, power=1.5, sample_weight=w)
    _oof_rmse    = np.sqrt(mean_squared_error(y, oof_preds, sample_weight=w))
    _oof_mae     = mean_absolute_error(y, oof_preds, sample_weight=w)

    # ── Gini coefficient (Lorenz curve over exposure) ─────────────────────────
    _order    = np.argsort(oof_preds)
    _cum_loss = np.cumsum((y.values * w.values)[_order])
    _cum_loss = _cum_loss / _cum_loss[-1]
    _cum_exp  = np.cumsum(w.values[_order])
    _cum_exp  = _cum_exp / _cum_exp[-1]
    _gini     = 1 - 2 * float(np.trapezoid(_cum_loss, _cum_exp))

    # ── Portfolio calibration ──────────────────────────────────────────────────
    # A well-calibrated model's predicted total loss ≈ actual total loss.
    _actual_total    = (y.values * w.values).sum()
    _predicted_total = (oof_preds * w.values).sum()
    _calib_ratio     = _predicted_total / _actual_total  # 1.0 = perfect

    # ── Best iteration stats ───────────────────────────────────────────────────
    _best_iters = [_m.named_steps["model"].best_iteration for _m in fitted_models]

    # ── Summary table ──────────────────────────────────────────────────────────
    _summary = pd.DataFrame([
        ("OOF Tweedie deviance (p=1.5)",  f"{_oof_tweedie:.4f}",  "primary loss; lower is better"),
        ("OOF RMSE",                      f"€{_oof_rmse:,.0f}",    "sensitive to extreme claims"),
        ("OOF MAE",                       f"€{_oof_mae:,.0f}",     "typical per-policy error"),
        ("Gini coefficient",              f"{_gini:.4f}",          "0 = random, 1 = perfect ranking"),
        ("Portfolio calibration ratio",   f"{_calib_ratio:.4f}",   "predicted / actual total loss; 1.0 = perfect"),
        ("Best iteration (min / mean / max)",
         f"{min(_best_iters)} / {int(round(np.mean(_best_iters)))} / {max(_best_iters)}",
         "trees used per fold after early stopping"),
    ], columns=["metric", "value", "notes"])
    # ── Full diagnostic print for conclusions ─────────────────────────────────
    _sep = "=" * 60

    print(_sep)
    print("DATASET OVERVIEW")
    print(_sep)
    _n_policies = len(y)
    _total_exp  = float(w.sum())
    _mean_pp    = float((y * w).sum() / w.sum())
    _median_pp  = float(np.median(y))
    _total_loss = float((y * w).sum())
    print(f"  Policies                  : {_n_policies:,}")
    print(f"  Total exposure (years)    : {_total_exp:,.1f}")
    print(f"  Counted-claim rate        : {has_claim.mean():.4f}  ({has_claim.mean()*100:.2f}%)")
    print(f"  Positive-loss rate        : {(y > 0).mean():.4f}  ({(y>0).mean()*100:.2f}%)")
    print(f"  Exposure-weighted mean PP : €{_mean_pp:,.2f}")
    print(f"  Unweighted median PP      : €{_median_pp:,.2f}")
    print(f"  Total observed loss       : €{_total_loss:,.0f}")

    print(f"\n{_sep}")
    print("OOF PERFORMANCE METRICS")
    print(_sep)
    print(f"  Tweedie deviance (p=1.5)  : {_oof_tweedie:.6f}")
    print(f"  RMSE                      : €{_oof_rmse:,.2f}")
    print(f"  MAE                       : €{_oof_mae:,.2f}")
    print(f"  Gini coefficient          : {_gini:.6f}")
    print(f"  Portfolio calibration     : {_calib_ratio:.6f}  (1.0 = perfect)")
    print(f"  Actual total loss         : €{_actual_total:,.0f}")
    print(f"  Predicted total loss      : €{_predicted_total:,.0f}")

    print(f"\n{_sep}")
    print("PER-FOLD CV RESULTS")
    print(_sep)
    print(_fold_df.to_string(index=False))

    print(f"\n{_sep}")
    print("EARLY STOPPING - BEST ITERATIONS PER FOLD")
    print(_sep)
    for _i, _bi in enumerate(_best_iters, 1):
        print(f"  Fold {_i}: {_bi} trees")
    print(f"  Min / Mean / Max : {min(_best_iters)} / {int(round(np.mean(_best_iters)))} / {max(_best_iters)}")

    print(f"\n{_sep}")
    print("OOF PREDICTION DISTRIBUTION (€)")
    print(_sep)
    for _p in [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100]:
        print(f"  p{_p:3d}: €{np.percentile(oof_preds, _p):,.2f}")

    print(f"\n{_sep}")
    print("LIFT BY PREDICTED-RISK DECILE")
    print(_sep)
    _lift_tbl = lift_summary_df.copy()
    _lift_tbl["pred/actual"] = (
        _lift_tbl["Predicted PP"] / _lift_tbl["Actual PP"].replace(0, np.nan)
    ).round(4)
    print(_lift_tbl.to_string(index=False))

    print(f"\n{_sep}")
    print("SHAP FEATURE IMPORTANCE - mean |SHAP| (validation sample across folds)")
    print(_sep)
    for _fn, _sv in shap_importance.items():
        print(f"  {_fn:<25}: {_sv:.4f}")

    print(f"\n{_sep}")
    print("GAIN IMPORTANCE - avg across 5 folds")
    print(_sep)
    for _fn, _gv in gain_importance.items():
        print(f"  {_fn:<25}: {_gv:.4f}")

    mo.vstack([
        mo.md("## Training results summary"),
        mo.md("### Overall OOF performance"),
        _summary,
        mo.md("### Per-fold breakdown"),
        _fold_df,
    ])
    return


if __name__ == "__main__":
    app.run()
