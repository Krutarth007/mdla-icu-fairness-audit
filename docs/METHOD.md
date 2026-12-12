# The MDLA method

The **Missingness Demographic Leakage Audit (MDLA)** checks, before a clinical prediction model is switched on,
whether the pattern of measurements that were *not* taken carries demographic information, and whether that
information changes what the model does for any group. It was developed and evaluated for in-hospital mortality
prediction 24 hours after ICU admission, but every function in `mdla_audit` takes generic arrays and data frames.

Contents: [The four steps](#the-four-steps) · [Adjustment tiers](#step-1-adjustment-tiers) ·
[Comparator audits](#comparator-audits) · [Prerequisites at the deploying site](#prerequisites-at-the-deploying-site) ·
[Practical margins](#practical-margins) · [Decision rule](#decision-rule) · [Scope and limits](#scope-and-limits)

## The four steps

| Step | Question | Who can run it | What it needs | Main outputs | `mdla_audit` |
|---|---|---|---|---|---|
| 1 | **Who was measured?** Do testing rates differ by group, and does the difference remain among clinically similar patients? | Developer or deploying site | Input table, demographics, case-mix fields | Crude and adjusted differences in the probability of being tested (percentage points) by adjustment tier; within-hospital estimates | `rates_by_group`, `crude_differences`, `adjusted_differences`, `lpm_fixed_effects` |
| 2 | **Does absence predict group membership** beyond clinical context? | Developer or deploying site | As Step 1 | Cross-validated macro one-versus-rest AUROC from the absence indicators alone, permutation null, information share, and the AUROC gained over clinical context | `leakage_audit` |
| 3 | **Which measurements carry the signal?** | Developer or deploying site | As Step 1 | Chi-square, Cramér's V (raw and bias-corrected), Benjamini-Hochberg and Bonferroni control per indicator | `indicator_associations` |
| 4D | **Developer form:** does giving the model access to absence change its behavior for any group? | Developer, or a site that can retrain | Training data | Paired comparison of the same learner with absence hidden and visible, on the same patients, at a matched alert budget | `MDLAPreprocessor`, `compare_paired`, `subgroup_performance` |
| 4L | **Deploying-site form:** how much does a fitted model's output depend on whether a test was done, by group? | Deploying site | Query access to the fitted model, local inputs | Change in predicted risk and in alert status when a recorded measurement is hidden (`mask`) or an absent one is supplied (`fill`) | `missingness_probe` |

**One indicator per measurement concept.** Minimum, maximum and mean of the same vital sign come from one
measurement, so they share one absence indicator. The study used 30 concepts (29 model concepts plus troponin, which
enters as measured or not measured only).

### Step 1: adjustment tiers

Testing gaps mix the reason for admission, illness severity and the hospital with anything else. MDLA reports the
difference at each tier, so a reader sees how much each set of clinical reasons explains:

| Tier | Adds | Why |
|---|---|---|
| T1 | Age group, sex | Demographic composition |
| T2 | Insurance (for race) or race (for insurance) | Race and insurance overlap; separates the two pathways |
| T3 | Admission type and source, first ICU type, admitting service, calendar era, principal diagnosis chapter, hours in hospital before ICU, hours observed in the window | Reason for admission and opportunity to be measured |
| T4 | Severity and indication: lowest MAP, highest heart and respiratory rate, lowest SpO2, lowest GCS, temperature, invasive and non-invasive ventilation, vasopressors, Elixhauser score | Testing indications (**primary adjusted estimate**) |
| T5 | Arterial line in place | A care-process step on the pathway to blood gas testing, treated as a possible mediator |

Differences are average marginal differences in percentage points from logistic models (g-computation), standardized
to the whole cohort, with delta-method 95% intervals (cluster-robust when a hospital identifier is given). When a
concept is modeled, covariates derived from that same concept are dropped. In multi-hospital data, a within-hospital
(fixed-effects) estimate separates differences between hospitals from differences within them.

### Step 2: conditional leakage

A classifier that sees only the absence indicators predicts group membership. The decision-relevant quantity is the
**AUROC gained when absence is added to clinical context** (the Tier 4 covariates), with a paired bootstrap interval
and a likelihood-ratio test: only information beyond case mix is a candidate proxy. The permutation null (labels
shuffled, whole cross-validation re-run) shows what chance produces at the sample size, and the information share
(bits of group entropy removed) gives an effect size that does not saturate near AUROC 0.5. Benchmarks in the study:
race from age and sex only, and race from the measured values themselves.

### Step 4D: the developer-side paired comparison

For each learner (logistic regression, random forest, XGBoost in the study), the model that cannot see absence
(`impute`: training-median imputation) is compared with the same learner allowed to see it (`indicators`: one indicator
per concept; `native`: missing values passed to a learner that routes them). The model that sees absence is
thresholded to flag the **same share of patients** as the model that does not, so every change in who is flagged comes
from how absence reorders patients, not from a shifted threshold.

* *Behavior*, reported but not judged: change in sensitivity in each group, and alert decisions changed per 1,000
  patients (newly flagged and newly unflagged).
* *Harm*, judged against margins: the **excess** change relative to the reference group (sensitivity and alerts changed
  per 1,000) and the change in the max-minus-min AUROC and sensitivity gaps.

Uncertainty combines a stratified patient bootstrap on the primary split with repeated development splits (training,
threshold setting and testing re-run end to end).

### Step 4L: the query-only probe

A deploying site usually cannot retrain a purchased model, but it can score inputs. `mask` hides a measurement that was
recorded; `fill` supplies a reference value for one that was not. Summarized by group, this shows how much the model's
output depends on whether a test was done, and on whom that dependence falls.

## Comparator audits

MDLA was compared with what a team would otherwise run: overall validation (discrimination and calibration), a
**subgroup performance audit** at the deployed threshold, and an **explanation audit** of race-stratified feature
importance (SHAP). The study also audited the stored predictions of a commercial severity score (APACHE IVa) in
eICU-CRD, where absent inputs are scored as normal.

## Prerequisites at the deploying site

* **Input mapping.** Every input must come from the right local source and unit. In the study, the same model and
  threshold flagged 25.6% of eICU-CRD patients with a harmonized mapping and 47.7% with a naive mapping. Mapping is
  verified first; the naive mapping is reported as a stress test.
* **Local calibration.** Calibration-in-the-large is checked at the new site before and after local recalibration
  (global logistic, group-specific, partially pooled, isotonic or temperature scaling are all available in
  `mdla_audit`).

## Practical margins

Each check has a practical margin. The values below were fixed before the analysis in notebook 01 was run; they were
not preregistered, and the decision is re-derived at half and double these values.

| Margin | Default | Applies to |
|---|---|---|
| `testing_pp` | 5.0 percentage points | Step 1 adjusted difference in the probability of being tested |
| `leakage_delta_auroc` | 0.02 | Step 2 macro AUROC gained by adding absence to clinical context |
| `sens_change` | 0.05 | Step 4D change in subgroup sensitivity when absence becomes visible |
| `flips_per_1000` | 20 | Step 4D alert decisions changed per 1,000 patients in a subgroup |
| `auroc_gap_change` | 0.02 | Step 4D change in the max-minus-min subgroup AUROC gap |
| `sens_gap` | 0.10 | Subgroup sensitivity difference versus the reference group |
| `citl` | 0.20 | Absolute calibration-in-the-large, log-odds |
| `worst_group_ece` | 0.03 | Worst-group ECE after local recalibration |
| `oe_ratio` | 0.10 | Absolute observed:expected minus 1 for a deployed model in a subgroup |

`classify_margin(est, lo, hi, margin)` returns **Negligible** (interval entirely inside the margin), **Important**
(interval entirely beyond it) or **Inconclusive** (otherwise). When a check has several components (for example one
per group), the worst verdict is kept.

## Decision rule

Checks have one of four roles: *screen* (Steps 1 and 2), *harm* (Step 4D and the subgroup audit of the configuration
being deployed), *calibration*, and *prerequisite* (input mapping; reported, and must pass before the rule is read).
`decision_from_checks` then applies a rule fixed in advance:

* **RED**: any harm check is Important.
* **AMBER**: the screen is positive and no harm check is Important; or any harm check is Inconclusive; or a
  calibration check is Important (local recalibration needed). Deploy only with the stated mitigation and monitoring.
* **GREEN**: otherwise.

Two definitions of a positive screen are available. `screen_rule="detectable"` (primary, precautionary): any screen
interval excludes zero. `screen_rule="margin"`: a screen check is Important or Inconclusive against its margin. In
large development cohorts small differences are almost always detectable, so the study reports both. In the study,
all four configurations were **AMBER** under both screen rules and at half, default and double margins
([`results/tables/core_governance_decisions.csv`](../results/tables/core_governance_decisions.csv)); the actions for
each actor are in
[`results/tables/core_governance_actions_by_actor.csv`](../results/tables/core_governance_actions_by_actor.csv).

## Scope and limits

MDLA is a retrospective, pre-deployment audit. The study evaluated candidate models and the stored predictions of a
commercial severity score; patient outcomes after deployment were not studied, and MDLA has not yet been tested on a
deployed machine-learning decision support product. Margins are governance choices that a local committee should set
and document. Race and ethnicity categories follow the source databases.
