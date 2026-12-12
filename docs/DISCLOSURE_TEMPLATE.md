# Missingness disclosure template

A hospital that buys or builds a prediction model rarely learns how often each input is absent, for whom, and what
the model does when it is. [`results/missingness_disclosure_template.json`](../results/missingness_disclosure_template.json)
is a machine-readable template for that disclosure, filled in for the four model configurations of the study
(`XGB_impute`, `XGB_indicators`, `XGB_native`, `LR_indicators`). A flat version of the same content is in
[`results/tables/supp_missingness_disclosure_flat.csv`](../results/tables/supp_missingness_disclosure_flat.csv).

## Structure

One entry per model configuration:

| Field | Content |
|---|---|
| `model` | Model and how it handles absent inputs |
| `intended_use` | Prediction target and timing |
| `training_data` | Source, years, number of training patients, number of sites |
| `inputs` | One record per measurement concept (below) |
| `missingness_leakage` | Step 2 results: race and insurance leakage AUROC with intervals, permutation null, gain beyond clinical context |
| `step4D_vs_model_without_access` | Step 4D results against the same learner with absence hidden (empty for the `impute` model itself) |
| `step4D_threshold_mode` | How thresholds were matched in Step 4D (matched alert budget) |
| `performance_by_missingness_burden` | AUROC, ECE, sensitivity and share flagged by number of absent concepts |
| `threshold` | The alert threshold of the configuration |
| `recommended_local_checks` | What a deploying site should run before go-live |

Each record in `inputs`:

| Field | Content |
|---|---|
| `concept` | Measurement concept (for example heart rate, lactate) |
| `derived_inputs` | The model inputs computed from it (for example `hr_min`, `hr_max`, `hr_mean`) |
| `used_by_model` | Whether the concept is a model input or audited only |
| `missing_pct_training` | Percentage of training patients with no value |
| `missing_pct_by_race`, `missing_pct_by_sex`, `missing_pct_by_insurance` | The same, by subgroup |
| `handling` | What the model does when the input is absent: training-median imputation (absence hidden), imputation plus an absence indicator, native routing by the learner, or not a model input |

## Example (one input of `XGB_impute`)

```json
{
  "concept": "Heart rate",
  "derived_inputs": ["hr_min", "hr_max", "hr_mean"],
  "used_by_model": true,
  "missing_pct_training": 0.13,
  "missing_pct_by_race": {"White": 0.15, "Black": 0.09, "Hispanic": 0.32, "Asian": 0.0, "Other": 0.0, "Unknown": 0.06},
  "missing_pct_by_sex": {"Male": 0.13, "Female": 0.12},
  "missing_pct_by_insurance": {"Medicare": 0.14, "Medicaid": 0.12, "Other": 0.11},
  "handling": "training-median imputation; absence not visible to the model"
}
```

## Using it for your own model

* **Developers and vendors:** publish one entry per released configuration, computed on the training data, and update
  it with each retraining.
* **Deploying sites:** recompute `missing_pct_*` on local data and compare with the vendor's values; large differences
  point to a mapping problem or a different testing practice, and are a reason to run MDLA Steps 1 to 3 and the
  Step 4L probe locally before go-live (`recommended_local_checks`).
* **Governance committees:** keep the disclosure with the decision record (`core_governance_checks.csv` and
  `core_governance_decisions.csv` show what such a record contains).

`mdla_audit.rates_by_group` gives the subgroup percentages; the notebook section that writes the template
(Section 17 of notebook 01) shows how the remaining fields are assembled.
