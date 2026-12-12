# Use MDLA on your own model

`mdla_audit` takes plain arrays and data frames, so it works with any tabular clinical prediction model and any
grouping variable. This page walks through each step with code that has been run end to end (on the simulated cohort
of [`00_quickstart_synthetic_demo.ipynb`](../notebooks/00_quickstart_synthetic_demo.ipynb)). The method itself is
described in [METHOD.md](METHOD.md).

## Install

```bash
pip install "git+https://github.com/Krutarth007/mdla-icu-fairness-audit.git#subdirectory=mdla_audit_pkg"
```

Dependencies: numpy, pandas, scipy, scikit-learn and statsmodels. Python 3.9 or later.

## What you need

| Object | Shape | Used in |
|---|---|---|
| `df` | one row per patient: `tested_<concept>` (0/1) for each measurement concept, the group column (here `race`), adjustment covariates, and a site identifier if there is more than one hospital | Steps 1 to 3 |
| `absent` | 0/1 data frame, one column per measurement concept, 1 = not measured in the prediction window | Steps 2 and 3 |
| `context` | numeric matrix of the clinical context (the covariates of your primary adjustment tier) | Step 2 |
| `X_train`, `y_train`, `X_test`, `y_test`, `race_test` | model inputs with `NaN` where a value was not measured, outcomes and group labels | Step 4D |
| `predict_fn` | any function that takes raw inputs (`NaN` = not measured) and returns predicted risk | Step 4L |
| `X_site`, `y_site` | inputs and outcomes at the deploying site | Calibration |

**Define absence per measurement concept, not per derived input.** If a model uses the minimum, maximum and mean heart
rate, these come from one measurement and share one indicator; otherwise one absent test is counted three times.

## Setup

```python
import numpy as np, pandas as pd
import mdla_audit as M

ORDER = ["White", "Black", "Hispanic", "Asian"]          # reference group first
MARGINS = dict(testing_pp=5.0, leakage_delta_auroc=0.02, sens_change=0.05,
               flips_per_1000=20.0, sens_gap=0.10, citl=0.20)
```

Margins are governance choices. The values above are the study defaults; agree yours locally, write them down before
you look at the results, and report the decision at half and double the values.

## Step 1. Who was measured?

```python
# df: one row per patient with tested_<concept> (0/1), "race", covariates and "hospital"
step1 = pd.concat([
    M.adjusted_differences(df, f"tested_{c}", "race", "White", ORDER[1:],
                           categorical=["sex", "hospital"], numeric=["age", "sofa"],
                           cluster="hospital", tier="T4").assign(concept=c)
    for c in CONCEPTS], ignore_index=True)
step1["verdict"] = [M.classify_margin(e, l, h, MARGINS["testing_pp"])
                    for e, l, h in zip(step1.diff_pp, step1.lo_pp, step1.hi_pp)]
```

Repeat with each adjustment tier (see [METHOD.md](METHOD.md#step-1-adjustment-tiers)) to show how much of each gap case
mix explains. With several hospitals, `M.lpm_fixed_effects(..., fe="hospital")` gives the within-hospital difference.

## Step 2. Does absence predict group membership?

```python
# absent: 0/1 data frame, one column per measurement concept (1 = not measured)
# context: numeric matrix of clinical context (the Tier 4 covariates; one-hot encode categories)
context = pd.get_dummies(df[["age", "sofa", "sex", "hospital"]],
                         columns=["sex", "hospital"], drop_first=True).astype(float).values
leak = M.leakage_audit(absent.values, df["race"].values, ORDER, context=context)
print(leak["macro_auroc"], leak["perm_null_q95"], leak["delta_auroc"], leak["delta_auroc_ci"])
```

Read `macro_auroc` against `perm_null_q95` (what chance gives at your sample size), and act on `delta_auroc`: the
information in absence beyond clinical context.

## Step 3. Which measurements carry the signal?

```python
step3 = M.indicator_associations(absent, df["race"].values, ORDER)
```

## Step 4D. Developer: does access to absence change the model's behavior?

Train the same learner twice on the same patients, with absence hidden and visible, and compare them at a matched alert
budget:

```python
from sklearn.ensemble import HistGradientBoostingClassifier   # use your own learner here

CONCEPT_COLS = {c: [c] for c in CONCEPTS}      # concept -> its model inputs (e.g. hr_min, hr_max, hr_mean)
def fit(access, X_train, y_train):
    pre = M.MDLAPreprocessor(list(X_train.columns), CONCEPT_COLS, access=access).fit(X_train)
    clf = HistGradientBoostingClassifier(random_state=42).fit(pre.transform(X_train), y_train)
    return lambda D: clf.predict_proba(pre.transform(D))[:, 1]

f_hidden, f_visible = fit("impute", X_train, y_train), fit("indicators", X_train, y_train)
p_hidden, p_visible = f_hidden(X_test), f_visible(X_test)
budget = 0.20                                    # both models flag the same share of patients
thr_hidden, thr_visible = np.quantile(p_hidden, 1 - budget), np.quantile(p_visible, 1 - budget)
step4d = M.compare_paired(y_test, p_hidden, p_visible, thr_hidden, thr_visible, race_test, ORDER,
                          ref="White", gap_groups=ORDER)
```

`step4d` has one row per group and quantity. The harm quantities are `dd_sens_vs_ref` (excess change in sensitivity
versus the reference group), `dd_flips_per_1000_vs_ref` (excess alert decisions changed per 1,000) and, in the rows with
`group == "GAP"`, `d_gap_auroc` and `d_gap_sens`. For learners that route missing values natively, also compare
`access="native"`.

## Step 4L. Deploying site: query-only probe

```python
probe = M.missingness_probe(f_visible, X_test, CONCEPT_COLS, race_test, thr_visible, ORDER, mode="mask")
```

`flips_per_1000` and `mean_delta_pp` show, for each concept and group, how much the model's output depends on whether
the test was done. Use `mode="fill"` with `fill_values` to supply reference values for absent tests instead.

## Prerequisites at the deploying site: input mapping and calibration

Before reading any other check, confirm that every input comes from the right local source and unit: score the same
patients with your mapping and with a deliberately naive one, and compare the share flagged at the same threshold.
Then check calibration and recalibrate locally:

```python
p_site = f_visible(X_site)
citl = M.calibration_slope_citl(y_site, p_site)[1]          # calibration-in-the-large, log-odds
rng = np.random.default_rng(42)
boot = [M.calibration_slope_citl(y_site[i], p_site[i])[1]
        for i in (rng.integers(0, len(y_site), len(y_site)) for _ in range(200))]
citl_lo, citl_hi = np.percentile(boot, [2.5, 97.5])
ab = M.platt_fit(p_site[:n_fit], y_site[:n_fit])            # fit on part of the local data ...
p_recal = M.platt_apply(p_site[n_fit:], ab)                 # ... check on the rest
```

`group_platt_fit`, `partial_pool_fit`, `isotonic_fit` and `temperature_fit` are alternatives when calibration differs
by group.

## The decision

```python
rank = {"Negligible": 0, "Inconclusive": 1, "Important": 2}
rows = []
def add_check(check, role, components, margin):
    comps = [(float(e), float(l), float(h)) for e, l, h in components if pd.notna(e)]
    est, lo, hi = max(comps, key=lambda c: abs(c[0]))
    verdict = max((M.classify_margin(e, l, h, margin) for e, l, h in comps), key=rank.get)
    rows.append(dict(check=check, role=role, estimate=est, lo=lo, hi=hi, margin=margin,
                     verdict=verdict, detectable=any(l > 0 or h < 0 for _, l, h in comps)))

q = lambda name, groups: step4d[(step4d.quantity == name) & step4d.group.isin(groups)][["estimate", "lo", "hi"]].values
add_check("Step 1: adjusted testing difference", "screen", step1[["diff_pp", "lo_pp", "hi_pp"]].values, MARGINS["testing_pp"])
add_check("Step 2: leakage beyond clinical context", "screen", [(leak["delta_auroc"], *leak["delta_auroc_ci"])], MARGINS["leakage_delta_auroc"])
add_check("Step 4D: excess change in sensitivity vs White", "harm", q("dd_sens_vs_ref", ORDER[1:]), MARGINS["sens_change"])
add_check("Step 4D: excess alert changes vs White (per 1,000)", "harm", q("dd_flips_per_1000_vs_ref", ORDER[1:]), MARGINS["flips_per_1000"])
sg = M.subgroup_performance(y_test, p_visible, race_test, thr_visible, ORDER, ref="White")["table"]
sens = sg[(sg.metric == "sens") & sg.diff_vs_ref.notna()]
add_check("Subgroup audit: sensitivity difference vs White", "harm", sens[["diff_vs_ref", "diff_lo", "diff_hi"]].values, MARGINS["sens_gap"])
add_check("Calibration-in-the-large at the deploying site", "calibration", [(citl, citl_lo, citl_hi)], MARGINS["citl"])

decision = M.decision_from_checks(pd.DataFrame(rows))
print(decision["decision"], decision["reasons"])
```

Report the checks table and the decision together. If the decision is AMBER, the reasons say what to do: verify inputs,
recalibrate, monitor subgroup sensitivity and alert volume, and disclose missingness by subgroup
([DISCLOSURE_TEMPLATE.md](DISCLOSURE_TEMPLATE.md)).

## Function reference

All 30 public functions of `mdla_audit` (see the docstrings for arguments and returned columns):

| Function | Purpose |
|---|---|
| `clip_p` | Clip probabilities away from 0 and 1. |
| `logit` | Log-odds of a probability. |
| `fast_auc` | Rank-based AUROC (Mann-Whitney), tie-aware. Returns nan if one class. |
| `ece` | Expected calibration error with equal-width (default) or quantile bins. |
| `ici` | Integrated calibration index (Austin and Steyerberg 2019) via LOWESS. |
| `calibration_slope_citl` | Calibration slope and calibration-in-the-large (intercept with slope fixed at 1). |
| `binary_metrics` | Discrimination, calibration and operating characteristics at a threshold. |
| `newcombe_diff` | Newcombe hybrid score interval for p1 - p0 (method 10). Returns diff, lo, hi. |
| `bh_fdr` | Benjamini-Hochberg adjusted p-values (q-values). |
| `cramers_v` | Cramer's V and its bias-corrected version (Bergsma 2013). |
| `rates_by_group` | Percentage missing for each indicator column, overall and by group. |
| `crude_differences` | Crude percentage-point differences in missingness (comparator minus reference). |
| `adjusted_differences` | Adjusted percentage-point differences by g-computation from a logistic model. |
| `lpm_fixed_effects` | Within-cluster (fixed-effects) linear probability model. |
| `indicator_associations` | Chi-square, Cramer's V (raw and bias-corrected), BH-FDR and Bonferroni per indicator. |
| `leakage_audit` | Leakage of group membership from missingness indicators. |
| `subgroup_performance` | Group-wise metrics with stratified bootstrap intervals, signed differences versus a reference group, and max-minus-min gaps across ``gap_groups``. |
| `compare_paired` | Paired comparison of two models on the same patients (Step 4). |
| `classify_margin` | Classify an effect against a practical margin (two-sided equivalence logic). |
| `missingness_probe` | Deployer-side probe that needs only the ability to score inputs. |
| `platt_fit` | Logistic recalibration: logit(y) = a + b * logit(p). Returns (a, b). |
| `platt_apply` | Apply a fitted Platt recalibration. |
| `group_platt_fit` | Separate Platt fits per group; groups below the event/size floor use the global fit. |
| `group_platt_apply` | Apply group-specific Platt fits. |
| `partial_pool_fit` | Global Platt plus group offsets shrunk towards zero (normal prior, SD = tau on log-odds). |
| `isotonic_fit` | Isotonic recalibration; returns a fitted scikit-learn IsotonicRegression (use `.predict`). |
| `temperature_fit` | Single temperature T on the log-odds. lam > 0 adds lam * worst-group ECE to overall ECE (fairness-aware variant); lam = 0 minimises negative log-likelihood. |
| `dl_meta` | DerSimonian-Laird random-effects pooling of site-level estimates. |
| `MDLAPreprocessor` | Training-median imputation with optional concept-level missingness indicators. |
| `decision_from_checks` | Combine check verdicts into one pre-specified deployment recommendation. |
