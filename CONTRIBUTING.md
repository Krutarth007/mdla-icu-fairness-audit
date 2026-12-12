# Contributing

Thank you for your interest in MDLA.

* **Questions and bug reports:** open a [GitHub issue](https://github.com/Krutarth007/mdla-icu-fairness-audit/issues)
  with a minimal example. Please never post patient-level data, including extracts of MIMIC-IV or eICU-CRD.
* **Using MDLA on another model, outcome or dataset:** we would be glad to hear about it; an issue describing what you
  ran and what you found helps others.
* **Pull requests:** changes to `mdla_audit_pkg/` should come with a test in `tests/`; run
  `pip install ./mdla_audit_pkg pytest && pytest -q tests` before opening the request. The files in `results/` and
  `notebooks/01_mdla_icu_predeployment_audit.ipynb` are the published record of the study and are not edited.
