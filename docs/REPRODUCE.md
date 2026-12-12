# Reproduce the study

The published outputs in [`results/`](../results) come from one end-to-end run of
[`notebooks/01_mdla_icu_predeployment_audit.ipynb`](../notebooks/01_mdla_icu_predeployment_audit.ipynb), started
2026-12-07 and finished after 303 minutes, with seed 42. This page explains how to repeat it.

## 1. Data access

Both databases are free but credentialed. On [PhysioNet](https://physionet.org), complete the required human-subjects
training, request access and sign the data use agreement for:

* [MIMIC-IV v2.2](https://physionet.org/content/mimiciv/2.2/) (development cohort, 2008 to 2019)
* [eICU-CRD v2.0](https://physionet.org/content/eicu-crd/2.0/) (208 US hospitals, 2014 to 2015; 207 contribute to the cohort)

Download the CSV files. The notebook accepts each table as `<table>.csv`, `<table>.csv.gz`, or a folder named
`<table>.csv` that contains `<table>.csv`, and reads very large tables in chunks.

## 2. Environment

The run used Python 3.11.5 on Windows 10 with the versions recorded in
[`results/run_manifest.json`](../results/run_manifest.json):

| Package | Version |
|---|---|
| numpy | 1.24.4 |
| pandas | 2.3.3 |
| scikit-learn | 1.3.0 |
| xgboost | 3.2.0 |
| scipy | 1.11.1 |
| statsmodels | 0.14.0 |
| matplotlib | 3.7.2 |

```bash
conda create -n mdla python=3.11.5
conda activate mdla
pip install -r requirements.txt
```

`requirements.txt` pins these versions and adds the packages the notebook also uses (shap for the explanation audit,
pyarrow for the Parquet cache, tqdm, Jupyter). Newer versions also work for the `mdla_audit` library (the automated
tests run on Python 3.10 to 3.13 with current releases), but exact numerical agreement with `results/` is only expected
with the pinned versions.

## 3. Configure

Open the notebook and edit the configuration cell (Section 1):

| Setting | Meaning | Published run |
|---|---|---|
| `MIMIC_BASE`, `EICU_BASE` | Folders that hold the downloaded CSV files | local paths |
| `FAST_MODE` | `True` gives a quick smoke test with small bootstrap, permutation and repeat counts | `False` |
| `SEED` | Random seed for every stochastic step | 42 |
| `RUN_EICU` | eICU-CRD replication, APACHE IVa audit, transport and local recalibration | `True` |
| `RUN_RF` | Random forest learner (the slowest) | `True` |
| `RUN_SIMULATION` | S5 semi-synthetic dose-response | `True` |
| `RUN_GRIDSEARCH` | Tune hyperparameters (otherwise use the defaults in the notebook) | `True` |
| `RUN_SHAP_RF` | TreeSHAP for the random forest on a subsample | `True` |
| `N_BOOT`, `N_PERM`, `N_CV_REPEATS`, `N_STEP4_REPEATS`, `N_STEP4_REP_RF` | Bootstrap replicates, permutations, cross-validation repeats, repeated development splits | 1000, 200, 5, 20, 10 |
| `MARGINS` | Practical margins ([METHOD.md](METHOD.md#practical-margins)) | study defaults |

## 4. Run

Run all cells, top to bottom. Heavy extraction steps cache their results in `mdla_revision_outputs/cache/`, so a
second run starts from the cache. The published run took about 303 minutes on a workstation with 14 logical cores
(`N_JOBS` = 13). A `FAST_MODE` run is much shorter.

The notebook writes:

* `mdla_revision_outputs/`: `tables/`, `figures/`, `key_results.json`, `run_summary.txt`, `run_manifest.json`,
  `missingness_disclosure_template.json` (this is `results/` in the repository);
* `mdla_revision_outputs/cache/`: **patient-level extracts. Never commit or share this folder** (PhysioNet data use
  agreement). It is excluded by `.gitignore`;
* `mdla_audit_pkg/`: the `mdla_audit` library (Section 2 of the notebook writes it, so the library and the analysis can
  never drift apart). The copy in this repository was taken from that cell, and `tests/` checks they are identical.

## 5. Draw the paper's figures

Run [`notebooks/02_publication_figures.ipynb`](../notebooks/02_publication_figures.ipynb), or from the repository
root:

```bash
python figure_code/mdla_figures.py results results/publication_figures
```

It reads only `tables/` and `key_results.json` and takes a few seconds. To draw from your own run, pass your
`mdla_revision_outputs` folder instead of `results`.

## 6. Compare with the published outputs

```bash
python tools/verify_results.py path/to/your/mdla_revision_outputs   # your run against its own manifest
python tools/verify_results.py results                              # the published files against theirs
```

Each run records the SHA-256 hash of every output file in its manifest, so the second command confirms that the files
in this repository are the ones the published run produced. To compare two runs, compare `key_results.json` and the
tables in `tables/`.

## Notes

* A warning that pandas wants a newer `bottleneck` is harmless.
* The eICU-CRD naive input mapping is kept on purpose (supplementary section S3) to measure what an interface mapping
  error does; all other eICU-CRD analyses use the harmonized mapping.
* The `SIMULATED` tables and figure come from a semi-synthetic simulation on MIMIC-IV, not from observed patients.
