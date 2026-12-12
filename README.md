# MDLA: a pre-deployment audit of missingness-encoded demographic information in ICU mortality prediction

[![tests](https://github.com/Krutarth007/mdla-icu-fairness-audit/actions/workflows/tests.yml/badge.svg)](https://github.com/Krutarth007/mdla-icu-fairness-audit/actions/workflows/tests.yml)
[![Open the quick start in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Krutarth007/mdla-icu-fairness-audit/blob/main/notebooks/00_quickstart_synthetic_demo.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)](mdla_audit_pkg/pyproject.toml)
[![Preprint](https://img.shields.io/badge/preprint-medRxiv-b31b1b)](https://doi.org/10.64898/2026.05.01.26352193)
[![Data](https://img.shields.io/badge/data-MIMIC--IV%20v2.2%20%7C%20eICU--CRD%20v2.0-2a6f97)](#data-access-and-privacy)
<!-- After the first Zenodo release, add the DOI badge here, for example:
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX) -->

**Does the pattern of which tests were *not* done tell a model who the patient is?** In intensive care, whether a
lactate, blood gas or troponin was measured depends on illness severity, on the hospital, and sometimes on the patient's
race or insurance. A model that can see absence can therefore use it as a demographic proxy. The **Missingness
Demographic Leakage Audit (MDLA)** is a four-step audit, with practical margins and a RED / AMBER / GREEN decision
rule, that a development team or a deploying hospital can run *before* a mortality model is switched on.

This repository holds everything behind the study: the audit library (`mdla_audit`), the full analysis notebook as
run on MIMIC-IV and eICU-CRD, every result table and figure, the code that draws each figure in the paper, and a
quick start that runs on simulated data in about a minute.

<p align="center">
  <img src="results/publication_figures/Graphical_Abstract.png" alt="Graphical abstract: missing tests carried a small racial signal, explained by case mix and hospital; input mapping and local calibration mattered more for deployment decisions. Decision: AMBER." width="900">
</p>

**Quick links:**
[Run it in 1 minute](#quick-start) ·
[Key results](#key-results) ·
[Use MDLA on your own model](#use-mdla-on-your-own-model) ·
[Reproduce the study](#reproduce-the-study) ·
[Repository map](#repository-map) ·
[How to cite](#how-to-cite)

---

## What MDLA asks

```mermaid
flowchart LR
    M["Candidate ICU<br/>mortality model"] --> S1
    subgraph SCREEN["Screen: is there a demographic signal in who was measured?"]
        direction TB
        S1["Step 1. Who was measured?<br/>adjusted testing differences,<br/>tiers T1 to T5"]
        S2["Step 2. Does absence predict group?<br/>leakage AUROC beyond clinical context"]
        S3["Step 3. Which measurements?<br/>Cramér's V with FDR control"]
        S1 --> S2 --> S3
    end
    subgraph HARM["Harm: does the model behave differently for any group?"]
        direction TB
        H4D["Step 4D, developer<br/>paired retraining, absence hidden vs visible,<br/>matched alert budget"]
        H4L["Step 4L, deploying site<br/>query-only probe of a fitted model"]
    end
    S3 --> H4D
    S3 --> H4L
    P["Prerequisites at the deploying site<br/>input mapping, local calibration"] --> D
    H4D --> D{"Decision rule"}
    H4L --> D
    D -->|"a harm check is Important"| RED["RED"]
    D -->|"screen positive, a harm check Inconclusive,<br/>or recalibration needed"| AMBER["AMBER"]
    D -->|"otherwise"| GREEN["GREEN"]
    classDef red fill:#f4cccc,stroke:#990000,color:#000
    classDef amber fill:#fde9c4,stroke:#b45f06,color:#000
    classDef green fill:#d9ead3,stroke:#38761d,color:#000
    class RED red
    class AMBER amber
    class GREEN green
```

Each check is judged against a **practical margin** fixed before the analysis was run: *Negligible* if its whole 95%
interval lies inside the margin, *Important* if the whole interval lies beyond it, and *Inconclusive* otherwise.
Margins, tiers and the rule are described in [`docs/METHOD.md`](docs/METHOD.md).

## Key results

Development: **MIMIC-IV v2.2, 50,827 ICU stays** (in-hospital mortality 10.2%). Replication and transport:
**eICU-CRD v2.0, 135,788 stays in 207 hospitals**. Primary model: XGBoost, internal AUROC 0.916 (95% CI 0.905 to 0.926).

| Question | Result |
|---|---|
| Step 1. Who was measured? | Largest adjusted testing gap 3.0 percentage points (AST, Hispanic vs White); no interval lies wholly beyond the 5-point margin |
| Step 2. Does absence predict race? | AUROC 0.555 (95% CI 0.547 to 0.560) from absent tests alone, against 0.592 from age and sex alone and a permutation-null 95th centile of 0.506 |
| ...beyond clinical context? | +0.000 (95% CI −0.001 to 0.002); within eICU-CRD hospitals +0.001; margin 0.02 |
| Step 3. Which measurements? | 16 of 30 measurement concepts associated with race at 5% FDR; largest Cramér's V 0.060 |
| Step 4D. Does access to absence change alerts? | 21 to 40 alert decisions per 1,000 changed in every group (logistic regression, random forest, XGBoost), but the excess change in sensitivity versus White patients ranged from −0.6 to +2.4 points and no excess change lay wholly beyond its margin |
| Simulated dose-response | Even at leakage AUROC up to 0.88, the mean excess change in sensitivity stayed at or below 2.3 points |
| Transport to new hospitals | The same model and threshold flagged 25.6% of patients with correct input mapping and 47.7% with a naive mapping; calibration-in-the-large was −0.50 to −1.23 log-odds with absence visible (−0.14 to −0.42 with absence hidden) before local recalibration |
| A commercial severity score (APACHE IVa, stored predictions) | Observed:expected deaths 0.71 (95% CI 0.65 to 0.76) for Black and 0.80 (0.76 to 0.84) for White patients: over-prediction, largest for Black patients |
| **Decision** | **AMBER** for all four configurations, at half, default and double margins: verify each input's source, recalibrate on local data, monitor subgroup sensitivity and alert volume, and disclose missingness by subgroup |

Every number above is read from [`results/key_results.json`](results/key_results.json) and
[`results/tables/`](results/tables). A plain-language summary of the run is in
[`results/run_summary.txt`](results/run_summary.txt).

## Quick start

**Option 1: in your browser (no installation, no credentialed data).**
Open [`notebooks/00_quickstart_synthetic_demo.ipynb`](notebooks/00_quickstart_synthetic_demo.ipynb) in
[Google Colab](https://colab.research.google.com/github/Krutarth007/mdla-icu-fairness-audit/blob/main/notebooks/00_quickstart_synthetic_demo.ipynb)
and choose *Run all*. It runs every MDLA step on a simulated ICU cohort, draws the results, and ends with a
RED / AMBER / GREEN decision. Move the `LEAK_STRENGTH` slider and run it again to see which checks respond.

**Option 2: install the audit library.**

```bash
pip install "git+https://github.com/Krutarth007/mdla-icu-fairness-audit.git#subdirectory=mdla_audit_pkg"
```

```python
import numpy as np, pandas as pd
import mdla_audit as M

rng = np.random.default_rng(0)
n = 5000
race = rng.choice(["White", "Black", "Hispanic", "Asian"], n, p=[.6, .2, .12, .08])
severity = rng.normal(size=n)                      # clinical context (here one covariate)
# 0/1 "not measured" indicators, one column per measurement concept
absent = pd.DataFrame({c: (rng.random(n) > 1 / (1 + np.exp(-severity))).astype(int)
                       for c in ["lactate", "blood_gas", "troponin"]})

# Step 2: does absence predict race, beyond clinical context?
leak = M.leakage_audit(absent.values, race, ["White", "Black", "Hispanic", "Asian"],
                       context=severity[:, None], n_boot=200, n_perm=50)
print(f"macro AUROC {leak['macro_auroc']:.3f}; gain beyond context {leak['delta_auroc']:+.4f}")
print(M.classify_margin(leak["delta_auroc"], *leak["delta_auroc_ci"], margin=0.02))   # Negligible
```

**Option 3: clone and explore the study outputs.**

```bash
git clone https://github.com/Krutarth007/mdla-icu-fairness-audit.git
cd mdla-icu-fairness-audit
pip install ./mdla_audit_pkg pytest
python tools/verify_results.py     # checks every output file against the SHA-256 hashes recorded by the run
pytest -q tests                    # 15 tests: the library, and that it is the exact code the study ran
```

## Use MDLA on your own model

`mdla_audit` is dataset-agnostic: it takes arrays or data frames of missingness indicators, group labels, outcomes and
predicted risks. The functions you need for each step:

| Step | You provide | Function |
|---|---|---|
| 1. Who was measured? | one row per patient: tested (0/1), group, covariates for each adjustment tier, hospital | `adjusted_differences`, `lpm_fixed_effects`, `crude_differences`, `rates_by_group` |
| 2. Does absence predict group? | absence indicator matrix, group labels, clinical context matrix | `leakage_audit` |
| 3. Which measurements? | absence indicator data frame, group labels | `indicator_associations` |
| 4D. Developer: hidden vs visible | outcomes and two sets of predictions (absence hidden, absence visible) | `MDLAPreprocessor`, `compare_paired`, `subgroup_performance` |
| 4L. Deploying site: query only | a scoring function and raw inputs | `missingness_probe` |
| Calibration at the new site | local outcomes and predictions | `calibration_slope_citl`, `platt_fit`, `group_platt_fit`, `partial_pool_fit`, `ece`, `ici` |
| Decision | one row per check with its verdict | `classify_margin`, `decision_from_checks` |

A step-by-step recipe, the expected input formats and the margins are in
[`docs/USE_ON_YOUR_MODEL.md`](docs/USE_ON_YOUR_MODEL.md). For vendors and buyers, the
[missingness disclosure template](docs/DISCLOSURE_TEMPLATE.md) lists what to report about absent inputs, by subgroup.

## Reproduce the study

<details>
<summary><b>Data access, environment and run time</b> (click to expand)</summary>

1. **Get credentialed access** to [MIMIC-IV v2.2](https://physionet.org/content/mimiciv/2.2/) and
   [eICU-CRD v2.0](https://physionet.org/content/eicu-crd/2.0/) on PhysioNet (CITI training and a signed data use
   agreement are required). Download the CSV files.
2. **Create the environment** used for the published run (recorded in
   [`results/run_manifest.json`](results/run_manifest.json)): Python 3.11.5 and

   ```bash
   pip install -r requirements.txt
   ```

3. **Point the notebook at your data.** In the configuration cell of
   [`notebooks/01_mdla_icu_predeployment_audit.ipynb`](notebooks/01_mdla_icu_predeployment_audit.ipynb), set
   `MIMIC_BASE` and `EICU_BASE` to your local folders. `FAST_MODE = True` runs a quick smoke test with small bootstrap
   and permutation counts.
4. **Run all cells.** The published run (seed 42, 1,000 bootstrap replicates, 200 permutations, 20 repeated
   development splits) took about 303 minutes on a Windows workstation with 14 logical cores. Outputs are written to
   `mdla_revision_outputs/`, which corresponds to [`results/`](results) here; patient-level extracts are cached in
   `mdla_revision_outputs/cache/`, which is excluded from version control and must never be shared.
5. **Draw the paper's figures** with
   [`notebooks/02_publication_figures.ipynb`](notebooks/02_publication_figures.ipynb) (a few seconds; reads only
   the result tables).
6. **Compare with the published outputs**: `python tools/verify_results.py path/to/mdla_revision_outputs`.

More detail: [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

</details>

## Repository map

| Path | What it is |
|---|---|
| [`notebooks/00_quickstart_synthetic_demo.ipynb`](notebooks/00_quickstart_synthetic_demo.ipynb) | Every MDLA step on simulated data, in about a minute; runs on Colab |
| [`notebooks/01_mdla_icu_predeployment_audit.ipynb`](notebooks/01_mdla_icu_predeployment_audit.ipynb) | The full study on MIMIC-IV and eICU-CRD, with all outputs exactly as run |
| [`notebooks/02_publication_figures.ipynb`](notebooks/02_publication_figures.ipynb) | Draws Figures 1 to 6, the graphical abstract and Supplementary Figure S4 from `results/` |
| [`mdla_audit_pkg/`](mdla_audit_pkg) | `mdla_audit`, the pip-installable audit library (30 public functions), written by notebook 01 |
| [`figure_code/mdla_figures.py`](figure_code/mdla_figures.py) | The figure code as a command-line script |
| [`results/`](results) | Every output of notebook 01: 77 tables, 15 analysis figures (PNG and PDF), key results, run summary, SHA-256 run manifest, missingness disclosure template |
| [`results/publication_figures/`](results/publication_figures) | The paper's figures and graphical abstract (PNG; PDF for the graphical abstract) |
| [`docs/`](docs) | [Method](docs/METHOD.md) · [Results guide](docs/RESULTS_GUIDE.md) · [Use on your model](docs/USE_ON_YOUR_MODEL.md) · [Reproduce](docs/REPRODUCE.md) · [Disclosure template](docs/DISCLOSURE_TEMPLATE.md) |
| [`tests/`](tests), [`tools/`](tools) | Tests and the output-integrity check, run automatically on every push |
| [`archive/v1/`](archive/v1) | The first version of the analysis (the preprint), kept for provenance |

<details>
<summary><b>Figure gallery</b> (click to expand)</summary>

| | |
|---|---|
| <img src="results/publication_figures/Figure_1.png" width="420"><br>**Figure 1.** Study overview: cohorts, the four audit steps and the decision | <img src="results/publication_figures/Figure_2.png" width="420"><br>**Figure 2.** Step 1: testing differences by group, crude and across adjustment tiers |
| <img src="results/publication_figures/Figure_3.png" width="420"><br>**Figure 3.** Step 2: leakage AUROC with permutation nulls, and the gain beyond clinical context | <img src="results/publication_figures/Figure_4.png" width="420"><br>**Figure 4.** Step 4D: alert decisions changed and excess changes versus White, three learners |
| <img src="results/publication_figures/Figure_5.png" width="420"><br>**Figure 5.** Replication across 207 eICU-CRD hospitals, within and between hospitals | <img src="results/publication_figures/Figure_6.png" width="420"><br>**Figure 6.** Audit of stored APACHE IVa predictions by race and blood gas status |

Supplementary Figure S4 (coded-condition completeness) is in
[`results/publication_figures/`](results/publication_figures); the 15 analysis figures written by notebook 01 are in
[`results/figures/`](results/figures). [`docs/RESULTS_GUIDE.md`](docs/RESULTS_GUIDE.md) maps every figure and table
to the question it answers.

</details>

## Data access and privacy

This repository contains **no patient-level data**. Every file in `results/` is an aggregate (counts, rates, model
metrics, intervals) produced by notebook 01; no table holds a subject, admission or stay identifier, and the test
suite checks this. The patient-level cache that notebook 01 writes (`mdla_revision_outputs/cache/`, Parquet and pickle
files) is excluded by [`.gitignore`](.gitignore) and must not be shared, in line with the PhysioNet data use
agreements. To rerun the analysis, obtain your own credentialed access to MIMIC-IV and eICU-CRD.

## How to cite

If you use MDLA, the `mdla_audit` library, the results or the figure code, please cite the paper and the software.
GitHub's **Cite this repository** button (top right) gives both, from [`CITATION.cff`](CITATION.cff).

```bibtex
@article{patel2026mdla,
  title   = {Unmeasured but Not Unbiased: The Missingness Demographic Leakage Audit (MDLA) for
             Calibration-Aware Fairness Evaluation in Critical Care Mortality Prediction},
  author  = {Patel, Krutarth and Beedala, Phanindra},
  journal = {medRxiv},
  year    = {2026},
  doi     = {10.64898/2026.05.01.26352193},
  note    = {Preprint}
}

@software{patel2026mdla_software,
  title   = {{MDLA}: Missingness Demographic Leakage Audit for ICU mortality prediction (mdla-icu-fairness-audit)},
  author  = {Patel, Krutarth and Beedala, Phanindra},
  year    = {2026},
  version = {2.0.0},
  license = {MIT},
  url     = {https://github.com/Krutarth007/mdla-icu-fairness-audit}
}
```

Please also cite the data sources:
Johnson A, Bulgarelli L, Pollard T, Horng S, Celi LA, Mark R. MIMIC-IV (version 2.2). PhysioNet; 2023
([doi:10.13026/6mm1-ek67](https://doi.org/10.13026/6mm1-ek67)), and Johnson AEW, et al. *Sci Data* 2023;10:1
([doi:10.1038/s41597-022-01899-x](https://doi.org/10.1038/s41597-022-01899-x));
Pollard T, Johnson A, Raffa J, Celi LA, Badawi O, Mark R. eICU Collaborative Research Database (version 2.0).
PhysioNet; 2019 ([doi:10.13026/C2WM1R](https://doi.org/10.13026/C2WM1R)), and Pollard TJ, et al. *Sci Data*
2018;5:180178 ([doi:10.1038/sdata.2018.178](https://doi.org/10.1038/sdata.2018.178));
and PhysioNet: Pollard T, et al. PhysioNet as a global platform for biomedical research. *Nature Health* 2026
([doi:10.1038/s44360-026-00096-z](https://doi.org/10.1038/s44360-026-00096-z)).

## Versions

**v2.0.0** (this version): the revised audit, with adjustment tiers, conditional leakage with permutation nulls,
developer-side (4D) and deploying-site (4L) model checks at a matched alert budget, practical margins and a decision
rule, eICU-CRD replication across 207 hospitals, transport and local recalibration, and an audit of stored APACHE IVa
predictions. **v1** (the preprint) is preserved in [`archive/v1/`](archive/v1). See [`CHANGELOG.md`](CHANGELOG.md).

## License and contact

Code is released under the [MIT License](LICENSE). Questions, bug reports and ideas are welcome as
[GitHub issues](https://github.com/Krutarth007/mdla-icu-fairness-audit/issues); see [`CONTRIBUTING.md`](CONTRIBUTING.md).
Corresponding author: Krutarth Patel ([ORCID 0009-0002-8748-8098](https://orcid.org/0009-0002-8748-8098)),
krutarthpatel1997@gmail.com.
