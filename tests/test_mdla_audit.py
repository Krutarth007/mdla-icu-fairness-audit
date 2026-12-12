"""Tests for the mdla_audit package and for the integrity of the published study outputs.

Run from the repository root:  pip install ./mdla_audit_pkg pytest  &&  pytest -q tests
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

import mdla_audit as M

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))


# ---------------------------------------------------------------- integrity of the repository
def test_package_is_the_code_the_study_ran():
    """mdla_audit_pkg/mdla_audit/core.py must equal the %%writefile cell of the analysis notebook."""
    nb = json.loads((ROOT / "notebooks" / "01_mdla_icu_predeployment_audit.ipynb").read_text(encoding="utf-8"))
    magic = "%%writefile mdla_audit_pkg/mdla_audit/core.py"
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code" and "".join(c["source"]).startswith(magic)]
    assert len(cells) == 1
    body = cells[0].split("\n", 1)[1]
    core = (ROOT / "mdla_audit_pkg" / "mdla_audit" / "core.py").read_text(encoding="utf-8")
    assert core.rstrip("\n") == body.rstrip("\n")


def test_results_match_run_manifest():
    from verify_results import verify
    r = verify(ROOT / "results")
    assert not r["bad"] and not r["missing"], (r["bad"], r["missing"])
    assert len(r["ok"]) >= 100


def test_no_patient_level_tables():
    for f in (ROOT / "results" / "tables").glob("*.csv"):
        cols = [c.lower() for c in pd.read_csv(f, nrows=0).columns]
        assert not any(k in c for c in cols for k in ("subject_id", "hadm_id", "stay_id", "patientunitstayid", "uniquepid")), f.name


# ---------------------------------------------------------------- statistics helpers
def test_fast_auc_matches_definition():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    s = rng.normal(size=400) + y
    pos, neg = s[y == 1], s[y == 0]
    brute = (np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :])) / (len(pos) * len(neg))
    assert M.fast_auc(y, s) == pytest.approx(brute)


@pytest.mark.parametrize("est,lo,hi,verdict", [(0.5, 0.1, 0.9, "Negligible"), (3.0, 2.0, 4.0, "Important"),
                                               (-3.0, -4.0, -2.0, "Important"), (0.8, -0.5, 2.0, "Inconclusive")])
def test_classify_margin(est, lo, hi, verdict):
    assert M.classify_margin(est, lo, hi, 1.0) == verdict


def test_bh_fdr_is_monotone_and_bounded():
    q = M.bh_fdr(np.array([0.001, 0.01, 0.03, 0.04, 0.5]))
    assert np.all((q >= 0) & (q <= 1))
    assert np.all(np.diff(np.sort(q)) >= 0)


# ---------------------------------------------------------------- audit steps on simulated data
@pytest.fixture(scope="module")
def sim():
    rng = np.random.default_rng(1)
    n = 3000
    groups = rng.choice(["A", "B", "C"], n, p=[.6, .25, .15])
    sev = rng.normal(size=n)
    ind = pd.DataFrame({f"m{k}": (rng.random(n) > 1 / (1 + np.exp(-(sev + (groups == "B") * 0.8 * (k == 0))))).astype(int)
                        for k in range(5)})
    y = (rng.random(n) < 1 / (1 + np.exp(-(-2 + 1.2 * sev)))).astype(int)
    return dict(n=n, groups=groups, sev=sev, ind=ind, y=y)


def test_leakage_audit_detects_planted_signal(sim):
    out = M.leakage_audit(sim["ind"].values, sim["groups"], ["A", "B", "C"], context=sim["sev"][:, None],
                          n_splits=3, n_repeats=1, n_boot=50, n_perm=20, seed=0)
    assert out["macro_auroc"] > out["perm_null_q95"]
    assert out["delta_auroc"] > 0


def test_indicator_associations_flags_planted_indicator(sim):
    res = M.indicator_associations(sim["ind"], sim["groups"], ["A", "B", "C"])
    assert res.iloc[0]["indicator"] == "m0"


def test_compare_paired_identical_models_change_nothing(sim):
    p = 1 / (1 + np.exp(-(-2 + 1.2 * sim["sev"])))
    thr = np.quantile(p, 0.8)
    res = M.compare_paired(sim["y"], p, p, thr, thr, sim["groups"], ["A", "B", "C"], ref="A", n_boot=20, seed=0)
    flips = res[res["quantity"] == "flips_per_1000"]["estimate"]
    assert np.allclose(flips, 0)


def test_preprocessor_access_modes():
    X = pd.DataFrame({"a": [1.0, np.nan, 3.0, 4.0], "b": [np.nan, 2.0, 2.0, np.nan]})
    cc = {"A": ["a"], "B": ["b"]}
    assert M.MDLAPreprocessor(["a", "b"], cc, "impute").fit(X).transform(X).shape == (4, 2)
    Z = M.MDLAPreprocessor(["a", "b"], cc, "indicators").fit(X).transform(X)
    assert Z.shape == (4, 4) and Z[:, 2:].sum() == 3
    assert np.isnan(M.MDLAPreprocessor(["a", "b"], cc, "native").fit(X).transform(X)).sum() == 3


def test_decision_rule():
    def checks(*rows):
        return pd.DataFrame(rows, columns=["check", "role", "verdict", "detectable"])
    assert M.decision_from_checks(checks(("s", "screen", "Negligible", False), ("h", "harm", "Important", True)))["decision"] == "RED"
    assert M.decision_from_checks(checks(("s", "screen", "Negligible", False), ("h", "harm", "Inconclusive", False)))["decision"] == "AMBER"
    assert M.decision_from_checks(checks(("s", "screen", "Negligible", False), ("c", "calibration", "Important", True),
                                         ("h", "harm", "Negligible", False)))["decision"] == "AMBER"
    assert M.decision_from_checks(checks(("s", "screen", "Negligible", False), ("h", "harm", "Negligible", False)))["decision"] == "GREEN"


def test_platt_recalibration_removes_offset():
    rng = np.random.default_rng(2)
    z = rng.normal(-2, 1, 5000)
    y = (rng.random(5000) < 1 / (1 + np.exp(-z))).astype(int)
    p_bad = 1 / (1 + np.exp(-(z + 1.0)))                       # over-predicts by 1 log-odds unit
    ab = M.platt_fit(p_bad, y)
    assert abs(M.calibration_slope_citl(y, M.platt_apply(p_bad, ab))[1]) < 0.1
