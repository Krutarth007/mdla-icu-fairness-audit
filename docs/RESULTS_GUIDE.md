# Guide to `results/`

`results/` is the output folder of
[`notebooks/01_mdla_icu_predeployment_audit.ipynb`](../notebooks/01_mdla_icu_predeployment_audit.ipynb) (written by the
notebook as `mdla_revision_outputs/`), unchanged, plus the paper's figures in `publication_figures/`. Every file is an
aggregate; none holds patient-level data. Run `python tools/verify_results.py` to check each file against the SHA-256
hash recorded at the end of the run.

```
results/
├── key_results.json                   headline numbers, one key per quantity (read by the figure code)
├── run_summary.txt                    the run in nine plain-language lines
├── run_manifest.json                  start and end time, seed, configuration, margins, package versions, SHA-256 of every file
├── missingness_disclosure_template.json   per-model disclosure of absent inputs by subgroup (see DISCLOSURE_TEMPLATE.md)
├── tables/                            77 CSV tables: core_* (main analyses), supp_* (supplementary), fig*_data (data behind figures)
├── figures/                           15 analysis figures drawn by notebook 01, each as PNG and PDF
└── publication_figures/               the paper's Figures 1 to 6, graphical abstract and Supplementary Figure S4 (notebook 02)
```

Conventions: percentages and percentage points (`pp`) are on a 0 to 100 scale unless a column says otherwise; `lo`
and `hi` are 95% interval bounds; `White` is the reference group for race; `T1` to `T5` are the Step 1 adjustment
tiers ([METHOD.md](METHOD.md#step-1-adjustment-tiers)); `impute`, `indicators` and `native` are the three kinds of access
to absence; `LR`, `RF` and `XGB` are logistic regression, random forest and XGBoost. Tables marked `SIMULATED` come
from a semi-synthetic simulation, not from observed patients.

## `key_results.json`

| Key prefix | Content |
|---|---|
| `n_*`, `mortality_*` | Cohort sizes and in-hospital mortality (MIMIC-IV development, splits, eICU-CRD, number of hospitals) |
| `leak_race_*`, `leak_ins_*` | Step 2 leakage for race and insurance: macro AUROC, interval, permutation null, information share, gain beyond context |
| `step1_*`, `step3_*` | Step 1 counts of detectable and beyond-margin differences; Step 3 counts at FDR and Bonferroni, largest Cramér's V |
| `xgb_internal_*` | Internal validation of the primary XGBoost model (AUROC, ECE, calibration-in-the-large, slope) |
| `step4_<learner>_<access>_*` | Step 4D per group: change in sensitivity, alerts changed per 1,000, excess versus White, change in gaps, as `[estimate, lo, hi]` |
| `xgb_<metric>_<group>` | Subgroup performance of the primary model at its threshold |
| `apache_*` | Audit of stored APACHE IVa predictions: n, exclusions, O:E and AUROC by group, leakage, calibration shifts |
| `eicu_*` | eICU-CRD replication (overall, within hospital, within hospital and context) and transport (harmonized vs naive mapping, worst-group ECE before and after recalibration) |
| `S5_*` | Simulated dose-response: leakage levels at which Step 4D harm would first become Important |
| `decision_*` | The decision for each configuration, with the detectable and the margin-based screen |

## Tables

### Cohorts and models

| File | What it answers |
|---|---|
| `core_table1_cohorts.csv` | Table 1: characteristics of the MIMIC-IV development cohort, its train, validation and test splits, and eICU-CRD |
| `supp_table1_mimic_by_race.csv` | Table 1 for MIMIC-IV by race group |
| `core_performance_internal_all_models.csv` | Internal performance of every learner and access mode, with thresholds and DeLong tests against XGBoost (impute) |
| `supp_hyperparameter_search.csv` | Hyperparameter grid, cross-validated log loss and AUROC, and the selected settings |
| `supp_tripod_ai_map.csv` | Where each TRIPOD+AI reporting item is addressed |
| `core_requirements_matrix.csv` | For each check: stage, actor, data and model access needed, skills, outputs |

### Step 1: who was measured?

| File | What it answers |
|---|---|
| `core_step1_missingness_rates_mimic.csv` | Percentage of stays with no recorded value for each concept, by race and by insurance (MIMIC-IV) |
| `core_step1_adjusted_differences_mimic.csv` | Crude and tier-adjusted differences versus the reference group, every concept, tier and group (MIMIC-IV) |
| `core_step1_indication_stratified.csv` | Testing gaps within strata of the clinical indication for the test |
| `core_step1_race_by_insurance_interaction.csv` | Whether the race gap differs by insurance (likelihood-ratio tests at T1 and T4) |
| `core_step1_3_merged_by_concept.csv` | One row per concept: missing rates by group, Step 3 association, and the Step 1 adjusted difference against the margin |
| `core_eicu_step1_rates.csv`, `core_eicu_step1_adjusted_differences.csv` | The same for eICU-CRD |
| `core_eicu_site_heterogeneity.csv` | Pooled Black-White differences across hospitals with prediction intervals, tau and I² |
| `supp_eicu_site_level_differences.csv` | Black-White difference for each concept in each eICU-CRD hospital (de-identified hospital id) |
| `supp_step1_intersectional_rates.csv`, `supp_race_by_insurance_composition.csv`, `supp_step1_race_attenuation_by_insurance.csv` | Race by insurance: joint rates, composition, and how much of the race gap insurance explains |

### Steps 2 and 3: does absence predict group, and which measurements?

| File | What it answers |
|---|---|
| `core_step2_leakage_mimic.csv` | Leakage AUROC for race and insurance, benchmarks (age and sex; measured values) and sensitivity analyses (MIMIC-IV) |
| `core_eicu_step2_leakage.csv` | Leakage in eICU-CRD: overall, within hospital, and within hospital plus clinical context |
| `fig3A_data_permutation_null_race.csv` | The 200 permutation-null AUROCs for race |
| `supp_step3_associations_race4.csv` | Indicator-level association with race (four named groups): chi-square, Cramér's V, q-values |
| `supp_step3_associations_race6.csv`, `..._insurance.csv`, `..._sex.csv` | The same for six race categories, insurance and sex |
| `core_eicu_step3_associations.csv` | Indicator-level associations in eICU-CRD |

### Step 4: model behavior

| File | What it answers |
|---|---|
| `core_step4D_summary.csv` | Step 4D across repeated development splits: every learner, access mode, threshold mode, group and quantity |
| `core_step4D_primary_split_bootstrap.csv` | Step 4D on the primary split with bootstrap intervals |
| `supp_step4D_repeated_splits_raw.csv` | Every repeated split (the raw input to the summary) |
| `core_step4L_probe.csv` | Step 4L probe: change in predicted risk and alerts when each concept is hidden (`mask`) or supplied (`fill`), by group |
| `core_missingness_contribution_to_risk.csv` | How much absence contributes to predicted risk, by group and model |
| `core_subgroup_performance_internal.csv`, `core_subgroup_gaps_internal.csv` | Subgroup performance audit and max-minus-min gaps (internal test set) |
| `supp_subgroup_performance_repeated_splits_raw.csv`, `..._summary.csv` | Subgroup performance across repeated splits |
| `core_explanation_audit_spearman.csv`, `supp_explanation_audit_mean_abs_shap_by_race.csv` | Explanation audit: rank agreement of race-stratified SHAP importance, and the importances |

### Audit of a commercial severity score (APACHE IVa, stored predictions in eICU-CRD)

| File | What it answers |
|---|---|
| `core_apache_performance_by_race.csv` | AUROC, O:E, calibration-in-the-large, slope, ECE and Brier score by race |
| `core_apache_input_missingness_by_race.csv` | How often each APACHE input was absent, by race |
| `core_apache_input_absence_adjusted.csv` | Adjusted differences in input absence by race |
| `core_apache_oe_by_race_and_input_absence.csv` | O:E by race and by whether each input was recorded |
| `core_apache_recalibration_models.csv` | Recalibration models: race and input absence terms |

### Transport, recalibration and governance

| File | What it answers |
|---|---|
| `supp_S3_transportability.csv` | Every model at eICU-CRD hospitals with harmonized and naive input mapping: AUROC, calibration, share flagged |
| `supp_mapping_missingness_comparison.csv` | Missing rates per concept under harmonized and naive mapping, against MIMIC-IV |
| `supp_S3_distribution_shift_ks.csv` | Distribution shift per input (Kolmogorov-Smirnov) under each mapping |
| `supp_S3_subgroup_performance_eicu.csv` | Subgroup performance at eICU-CRD hospitals |
| `supp_S4_recalibration_internal.csv` | Recalibration strategies compared internally (ECE, ICI, calibration-in-the-large, slope, worst-group ECE) |
| `supp_S4_local_recalibration_learning_curve.csv` | How many local patients each recalibration strategy needs |
| `supp_S4_site_level_recalibration.csv` | O:E per eICU-CRD hospital before and after recalibration |
| `core_governance_checks.csv` | Every check, its role, estimate, interval, margin and verdict, per configuration |
| `core_governance_decisions.csv` | RED / AMBER / GREEN per configuration at half, default and double margins, under both screen rules, with reasons |
| `core_governance_actions_by_actor.csv` | What the developer, the deploying site and the governance committee should do, and when |

### Supplementary analyses

| File | What it answers |
|---|---|
| `supp_S1_coded_condition_completeness.csv`, `supp_S1_measurement_to_code_cascade.csv`, `supp_S1_comorbidity_score_by_race_adjusted.csv` | S1. Absence that looks like a zero: whether a condition is coded given laboratory evidence, by group |
| `supp_S2_*` (6 files) | S2. Calendar era: missingness and leakage by era, race-by-era heterogeneity, temporal validation |
| `supp_S5_dose_response_SIMULATED.csv`, `..._summary_SIMULATED.csv`, `supp_S5_harm_threshold_SIMULATED.csv` | S5. **Simulated** dose-response: how large leakage must be before Step 4D harm becomes Important |
| `supp_S6_performance_by_missingness_burden.csv` | S6. Performance by number of absent concepts |
| `supp_S7_threshold_choice_subgroups.csv` | S7. Subgroup results under different threshold choices |
| `supp_S8_decision_curves.csv` | S8. Net benefit by group across thresholds |
| `supp_S9_class_weighting.csv` | S9. What class weighting does to calibration |
| `supp_missingness_disclosure_flat.csv` | The disclosure template as one flat table |
| `supp_eicu_nursecharting_labels.csv`, `supp_eicu_urine_labels.csv`, `supp_mimic_bloodgas_specimen.csv` | Source-label audits behind the harmonized mapping |

### Data behind the analysis figures

`fig2A_data.csv`, `fig2B_data.csv`, `fig3A_data_permutation_null_race.csv`, `fig4_data.csv`, `fig5_data.csv` and
`fig7A_data.csv` hold the exact values drawn in the corresponding panels of `results/figures/`.

## Figures

### The paper's figures (`results/publication_figures/`, drawn by notebook 02)

| File | Content | Closest analysis figure |
|---|---|---|
| `Figure_1.png` | Study overview: cohorts, the four audit steps, comparators and the decision | `fig1_study_overview` |
| `Figure_2.png` | Step 1: testing differences by group, crude and across adjustment tiers | `fig2_step1_who_was_measured` |
| `Figure_3.png` | Step 2: leakage AUROC with permutation nulls; the gain beyond clinical context | `fig3_step2_leakage` |
| `Figure_4.png` | Step 4D: alert decisions changed and excess changes versus White, three learners | `fig4_step4D_access_to_absence` |
| `Figure_5.png` | Replication across 207 eICU-CRD hospitals, within and between hospitals | `fig7_eicu_replication_and_sites` |
| `Figure_6.png` | Stored APACHE IVa predictions: O:E by race and by blood gas status | `fig6_apache_iva_audit` |
| `Supplementary_Figure_S4.png` | Coded-condition completeness given laboratory evidence | `figS4_coded_condition_completeness` |
| `Graphical_Abstract.png`, `.pdf` | One-page summary of the study and the decision | |

Print-ready CMYK TIFFs of Figures 1 to 6 are made by notebook 02 and are not committed (they are large).

### Analysis figures (`results/figures/`, drawn by notebook 01, PNG and PDF)

| File | Content |
|---|---|
| `fig1_study_overview` | Study overview |
| `fig2_step1_who_was_measured` | Step 1 by concept and tier |
| `fig3_step2_leakage` | Step 2 leakage and permutation null |
| `fig4_step4D_access_to_absence` | Step 4D across learners and access modes |
| `fig5_step4L_probe` | Step 4L probe by concept and group |
| `fig6_apache_iva_audit` | APACHE IVa audit |
| `fig7_eicu_replication_and_sites` | eICU-CRD replication and hospital-level differences |
| `figS1_cohort_flow` | Cohort flow |
| `figS2_step1_insurance_and_sex` | Step 1 for insurance and sex |
| `figS3_subgroup_performance_xgb` | Subgroup performance of the primary model |
| `figS4_coded_condition_completeness` | S1 coded-condition completeness |
| `figS5_local_recalibration_learning_curve` | S4 local recalibration learning curve |
| `figS6_dose_response_SIMULATED` | S5 simulated dose-response |
| `figS7_decision_curves_by_race` | S8 decision curves by race |
| `figS8_governance_decisions` | Decisions per configuration and margin scale |
