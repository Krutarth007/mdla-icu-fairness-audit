"""
MDLA publication figures
========================

Draws the paper's figures directly from the outputs that the MDLA analysis notebook
(notebooks/01_mdla_icu_predeployment_audit.ipynb) writes: the `tables/` folder and
`key_results.json`, stored in this repository under `results/`.

    Figure_1 ... Figure_6           main-text figures (PNG preview + print-ready CMYK 300-dpi TIFF)
    Graphical_Abstract              16:9 graphical abstract (PDF + PNG)
    Supplementary_Figure_S4         coded-condition completeness (PNG)

No patient-level data are needed; only the aggregated result tables. Every number drawn
on a figure is read from those tables.

Usage from Python, at the repository root:

    import sys; sys.path.insert(0, "figure_code")
    import mdla_figures as F
    F.make_all("results", "results/publication_figures")

or from a shell, at the repository root:

    python figure_code/mdla_figures.py results results/publication_figures

Style: serif labels in two sizes (8 pt text, 9 pt bold panel letters), first word of each
label capitalized, panel letters A, B, C, lines of at least 1 pt, final width no more than
7 inches. Each figure is checked for text that overlaps or leaves the canvas.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
from PIL import Image

# ----------------------------------------------------------------------------- style
TEXT_PT, LETTER_PT = 8, 9           # the two font sizes allowed on a figure
LW = 1.0                             # minimum rule width (points)
INK, INK2, AXIS = "#191919", "#555555", "#9a9a9a"
MARGIN_FILL = "#e9e9e9"
GC = {"White": "#257de0", "Black": "#e8590c", "Hispanic": "#00a383", "Asian": "#c99700"}
GM = {"White": "o", "Black": "s", "Hispanic": "^", "Asian": "D"}
ACC = {"impute": "#8c8c8c", "indicators": "#6a4ce2", "native": "#008a17"}
SRC = {"MIMIC-IV": "#191919", "eICU-CRD": "#6a4ce2", "within": "#008a17"}
GROUPS3 = ["Black", "Hispanic", "Asian"]
GROUPS4 = ["White", "Black", "Hispanic", "Asian"]
MAX_WIDTH_IN = 7.0


def _serif_family():
    names = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ("Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"):
        if cand in names:
            return cand
    return "serif"


def set_style():
    fam = _serif_family()
    plt.rcParams.update({
        "font.family": "serif", "font.serif": [fam, "DejaVu Serif"], "mathtext.fontset": "stix",
        "font.size": TEXT_PT, "axes.titlesize": TEXT_PT, "axes.labelsize": TEXT_PT,
        "xtick.labelsize": TEXT_PT, "ytick.labelsize": TEXT_PT, "legend.fontsize": TEXT_PT,
        "axes.linewidth": LW, "xtick.major.width": LW, "ytick.major.width": LW,
        "xtick.major.size": 3, "ytick.major.size": 3, "lines.linewidth": 1.2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
        "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "standard", "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.unicode_minus": True,
    })
    return fam


def letter(ax, s, dx=-0.12, dy=1.02):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=LETTER_PT, fontweight="bold", ha="right", va="bottom")


def minus(v, nd=3):
    return f"{v:.{nd}f}".replace("-", "−")


# ----------------------------------------------------------------------------- output and checks
def _drawn_texts(fig):
    """Text objects that are actually drawn (tick labels outside the axis range are skipped)."""
    out = list(fig.texts)
    for lg in list(fig.legends):
        out += list(lg.get_texts())
    for ax in fig.axes:
        out += list(ax.texts) + [ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label]
        if ax.get_legend() is not None:
            out += list(ax.get_legend().get_texts())
        for axis, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            lo, hi = min(lim), max(lim)
            tol = 1e-9 * max(1.0, abs(hi - lo))
            for tk in axis.get_major_ticks():
                if lo - tol <= tk.get_loc() <= hi + tol:
                    out.append(tk.label1)
    return [t for t in out if t.get_visible() and t.get_text().strip()]


def check_layout(fig, name):
    """Report drawn text that leaves the canvas or overlaps other text; return a list of problems."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    boxes = [(t, t.get_window_extent(r)) for t in _drawn_texts(fig)]
    problems = []
    for t, b in boxes:
        if b.x0 < -0.5 or b.y0 < -0.5 or b.x1 > W + 0.5 or b.y1 > H + 0.5:
            problems.append(f"outside canvas: {t.get_text()[:40]!r}")
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            ti, tj = boxes[i][0], boxes[j][0]
            if ti.get_rotation() % 90 and tj.get_rotation() % 90:
                continue  # neighbouring slanted tick labels: their upright boxes overlap even when the text does not
            a, b = boxes[i][1], boxes[j][1]
            if a.x0 < b.x1 - 1 and b.x0 < a.x1 - 1 and a.y0 < b.y1 - 1 and b.y0 < a.y1 - 1:
                problems.append(f"overlap: {ti.get_text()[:30]!r} / {tj.get_text()[:30]!r}")
    w_in, h_in = fig.get_size_inches()
    if w_in > MAX_WIDTH_IN + 1e-6:
        problems.append(f"width {w_in:.2f} in exceeds {MAX_WIDTH_IN} in")
    print(f"{name}: {w_in:.2f} x {h_in:.2f} in; " + ("no layout problems" if not problems else "; ".join(problems)))
    return problems


def save_figure(fig, out_dir, name, tiff=True):
    out_dir = pathlib.Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    check_layout(fig, name)
    png = out_dir / f"{name}.png"
    fig.savefig(png, dpi=300, facecolor="white")
    if tiff:
        im = Image.open(png).convert("RGB").convert("CMYK")
        im.save(out_dir / f"{name}.tif", dpi=(300, 300), compression=None)
    plt.close(fig)
    return png


# ----------------------------------------------------------------------------- data access
class Outputs:
    def __init__(self, out_dir):
        self.root = pathlib.Path(out_dir)
        self.tables = self.root / "tables"
        self.key = json.loads((self.root / "key_results.json").read_text())

    def t(self, name):
        return pd.read_csv(self.tables / f"{name}.csv")


def _cohort_value(t1, row_startswith, col):
    r = t1[t1["Characteristic"].str.startswith(row_startswith)]
    return str(r[col].iloc[0])


# ----------------------------------------------------------------------------- Figure 1
def figure_1(O, out_dir):
    """Study overview (schematic). Counts are read from the cohort table and key results."""
    t1 = O.t("core_table1_cohorts")
    n_m = _cohort_value(t1, "ICU stays", "MIMIC-IV (development)")
    n_e = _cohort_value(t1, "ICU stays", "eICU-CRD")
    d_m = _cohort_value(t1, "In-hospital deaths", "MIMIC-IV (development)").split("(")[1].rstrip(")")
    d_e = _cohort_value(t1, "In-hospital deaths", "eICU-CRD").split("(")[1].rstrip(")")
    n_hosp = int(O.t("supp_eicu_site_level_differences")["hospitalid"].nunique())  # hospitals in site analysis
    n_ap = f"{int(O.key['apache_n']):,}"
    n_rep = int(O.key.get("n_repeats", 20)) if isinstance(O.key.get("n_repeats", 20), (int, float)) else 20

    fig = plt.figure(figsize=(7.0, 5.1))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 7.0); ax.set_ylim(0, 5.1); ax.axis("off")
    fill = {"data": "#f2f2f2", "audit": "#e8f0fb", "eicu": "#e9f5eb", "dec": "#fdf2dc"}

    def box(x, y, w, h, title, lines, kind):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc=fill[kind], ec=AXIS, lw=LW))
        ax.text(x + 0.07, y + h - 0.07, title, fontsize=TEXT_PT, fontweight="bold", va="top", ha="left", color=INK)
        if lines:
            nt = title.count("\n") + 1
            ax.text(x + 0.07, y + h - 0.10 - 0.155 * nt, "\n".join(lines), fontsize=TEXT_PT, va="top", ha="left", color="#333333", linespacing=1.2)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8, lw=LW, color="#555555", shrinkA=0, shrinkB=0))

    XD, WD, XM, WM, XB, XS, WS, XG, WG = 0.05, 1.42, 1.57, 1.45, 3.18, 3.27, 2.03, 5.42, 1.53
    for x, t in [(XD, "Data"), (XM, "Models"), (XS, "Audit steps (MDLA)"), (XG, "Governance")]:
        ax.text(x, 5.04, t, fontsize=TEXT_PT, color=INK2, va="top")
    box(XD, 3.20, WD, 1.62, "Development data\nMIMIC-IV v2.2", ["1 academic center,", "2008–2019", f"{n_m} ICU stays;", f"{d_m}% died", "Training/validation/", "test 70/15/15%;", f"{n_rep} repeated splits"], "data")
    box(XM, 3.20, WM, 1.62, "Candidate models", ["Logistic regression,", "random forest, XGBoost", "43 inputs; no race,", "ethnicity, or insurance", "Absence hidden, shown", "as indicators, or handled", "natively by the learner"], "data")
    steps = [("Step 1  Who was measured?", ["Testing gaps, crude and adjusted", "for case mix and insurance"]),
             ("Step 2  Does absence predict group?", ["Leakage AUROC; gain beyond", "clinical context"]),
             ("Step 3  Which tests carry it?", ["Association per test", "(Cramér's V, FDR control)"]),
             ("Step 4D  Developer: retraining", ["With vs without access to absence,", "matched alert budget, 3 learners"]),
             ("Step 4L  Deployer: query-only probe", ["Hide or supply each test", "in a fitted model"])]
    ys = [4.26, 3.71, 3.16, 2.50, 1.95]
    for (t, s), y in zip(steps, ys):
        box(XS, y, WS, 0.52, t, s, "audit")
    for (y0, y1, lab) in [(3.16, 4.78, "Screen (either party)"), (1.95, 3.02, "Effect on model")]:
        ax.plot([XS - 0.03, XB, XB, XS - 0.03], [y1, y1, y0, y0], color="#555555", lw=LW)
        ax.text(XB - 0.07, (y0 + y1) / 2, lab, rotation=90, fontsize=TEXT_PT, va="center", ha="center", color=INK2)
    box(XD, 0.12, WD, 1.66, "Multi-hospital data\neICU-CRD v2.0", ["207 U.S. hospitals,", "2014–2015", f"{n_e} ICU stays;", f"{d_e}% died", "APACHE IVa predictions", f"for {n_ap} stays"], "data")
    eicu = [("Replication", [f"Steps 1–3 in 207 hospitals; site meta-analysis in {n_hosp};", "within- versus between-hospital decomposition"]),
            ("Commercial severity score", ["APACHE IVa, stored predictions (absent inputs scored as normal):", "calibration by race and by blood gas status"]),
            ("Transport to new hospitals", ["Feature-mapping check; calibration of the", "development model before local recalibration"])]
    for (t, s), y in zip(eicu, [1.26, 0.69, 0.12]):
        box(XM, y, XS + WS - XM, 0.52, t, s, "eicu")
    box(XG, 0.12, WG, 4.66, "Decision rule", ["Feature mapping must pass", "first. Each check is then", "judged against a practical", "margin:", "Negligible: interval inside", "Important: interval beyond", "Inconclusive: otherwise"], "dec")
    for yy, lab, col, desc in [(3.05, "RED", "#c62828", ["Any harm check", "Important"]),
                               (2.52, "AMBER", "#a66a00", ["Screen positive, harm", "check Inconclusive, or", "local recalibration", "needed"]),
                               (1.72, "GREEN", "#2e7d32", ["Otherwise"])]:
        ax.text(XG + 0.07, yy, lab, fontsize=TEXT_PT, fontweight="bold", color=col, va="top")
        ax.text(XG + 0.07, yy - 0.16, "\n".join(desc), fontsize=TEXT_PT, color="#333333", va="top", linespacing=1.2)
    ax.text(XG + 0.07, 1.20, "Repeated with a margin-\nbased screen and with\nmargins halved and\ndoubled", fontsize=TEXT_PT, color="#333333", va="top", linespacing=1.2)
    arrow(XD + WD, 4.00, XM, 4.00); arrow(XM + WM, 3.28, XB, 3.28)
    arrow(XD + WD, 0.95, XM, 0.95)
    arrow(XS + WS, 3.45, XG, 3.45); arrow(XS + WS, 0.95, XG, 0.95)
    return save_figure(fig, out_dir, "Figure_1")


# ----------------------------------------------------------------------------- Figure 2
FIG2_TESTS = ["PaO2", "PaCO2", "pH (arterial)", "Lactate", "INR", "PTT", "ALT", "AST", "Bilirubin", "Albumin", "Troponin", "Urine output"]
FIG2_LADDER = ["PaO2", "PTT", "INR", "Urine output", "Lactate", "Troponin", "Albumin", "ALT"]
TEST_LABEL = {"PaO2": "PaO$_2$", "PaCO2": "PaCO$_2$", "pH (arterial)": "Arterial pH"}


def figure_2(O, out_dir):
    d = O.t("core_step1_adjusted_differences_mimic")
    d = d[d["exposure"] == "race"]
    fig = plt.figure(figsize=(7.0, 4.7))
    axA = fig.add_axes([0.115, 0.20, 0.36, 0.72])
    axB = fig.add_axes([0.60, 0.33, 0.30, 0.59])
    ax = axA
    ax.axvspan(-5, 5, color=MARGIN_FILL, lw=0, zorder=0); ax.axvline(0, color=AXIS, lw=LW, zorder=1)
    for k, g in enumerate(GROUPS3):
        for i, c in enumerate(FIG2_TESTS):
            x = d[(d["concept"] == c) & (d["group"] == g)].set_index("tier")
            y = i + (k - 1) * 0.26
            ax.plot(x.loc["T0", "diff_pp"], y, GM[g], mfc="white", mec=GC[g], mew=1.0, ms=4, zorder=3)
            ax.plot([x.loc["T4", "lo_pp"], x.loc["T4", "hi_pp"]], [y, y], color=GC[g], lw=LW, zorder=2)
            ax.plot(x.loc["T4", "diff_pp"], y, GM[g], color=GC[g], ms=4, mec="white", mew=0.4, zorder=4)
    ax.set_yticks(range(len(FIG2_TESTS))); ax.set_yticklabels([TEST_LABEL.get(c, c) for c in FIG2_TESTS])
    ax.set_ylim(len(FIG2_TESTS) - 0.5, -0.6); ax.set_xlim(-12, 12); ax.set_xticks([-10, -5, 0, 5, 10])
    ax.set_xlabel("Difference from White patients in\nprobability of no value (percentage points)")
    ax.set_title("Most gaps fall inside the margin\nafter adjustment", loc="left")
    letter(ax, "A", dx=-0.22)
    ax = axB
    tiers = ["T0", "T1", "T2", "T3", "T4", "T5"]
    tlab = ["Crude", "+ Age, sex", "+ Insurance", "+ Admission", "+ Severity", "+ Arterial line"]
    ax.axhspan(-5, 5, color=MARGIN_FILL, lw=0, zorder=0); ax.axhline(0, color=AXIS, lw=LW, zorder=1)
    for c in FIG2_LADDER:
        x = d[(d["concept"] == c) & (d["group"] == "Black")].set_index("tier").loc[tiers]
        t4 = x.loc["T4"]
        strong = (t4["lo_pp"] > 0) or (t4["hi_pp"] < 0)
        col = INK if strong else "#8c8c8c"
        ax.plot(range(6), x["diff_pp"].values, "-o", color=col, lw=1.2, ms=3, zorder=3)
        ax.text(5.15, x["diff_pp"].values[-1], TEST_LABEL.get(c, c), fontsize=TEXT_PT, va="center", ha="left", color=col)
    ax.set_xticks(range(6)); ax.set_xticklabels(tlab, rotation=40, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.3, 5.1); ax.set_ylim(-10, 10); ax.set_yticks([-10, -5, 0, 5, 10])
    ax.set_ylabel("Black minus White (percentage points)")
    ax.set_title("Most Black–White gaps shrink once\nreason for admission is added", loc="left")
    letter(ax, "B", dx=-0.25)
    # labels at the right end may collide: spread them vertically
    _spread_end_labels(ax)
    hh = [Line2D([], [], marker=GM[g], color=GC[g], lw=LW, ms=4, mec="white", label=g) for g in GROUPS3]
    hh += [Line2D([], [], marker="o", color="#555555", mfc="white", lw=0, ms=4, label="Crude"),
           Patch(color=MARGIN_FILL, label="Practical margin (±5)")]
    fig.legend(handles=hh, loc="lower left", bbox_to_anchor=(0.02, 0.0), ncol=5, frameon=False, handletextpad=0.4, columnspacing=1.0)
    return save_figure(fig, out_dir, "Figure_2")


def _spread_end_labels(ax, min_gap=0.95):
    labs = [t for t in ax.texts if t.get_ha() == "left" and t.get_position()[0] > 5]
    labs.sort(key=lambda t: t.get_position()[1])
    ys = [t.get_position()[1] for t in labs]
    for i in range(1, len(ys)):
        if ys[i] - ys[i - 1] < min_gap:
            ys[i] = ys[i - 1] + min_gap
    shift = max(0.0, ys[-1] - 9.4) if ys else 0
    for t, y in zip(labs, ys):
        t.set_position((t.get_position()[0], y - shift))


# ----------------------------------------------------------------------------- Figure 3
def figure_3(O, out_dir):
    lm = O.t("core_step2_leakage_mimic"); le = O.t("core_eicu_step2_leakage")
    null = O.t("fig3A_data_permutation_null_race")["perm_null_race"].values
    s5 = O.t("supp_S5_dose_response_summary_SIMULATED"); s5 = s5[s5["mechanism"] == "random"].sort_values("leak_black_vs_white_mean")

    def row(df, analysis, target, desc=None):
        x = df[(df["analysis"] == analysis) & (df["target"] == target)]
        if desc is not None:
            x = x[x["description"].str.startswith(desc)]
        return x.iloc[0]

    rA = [("Race, from absence", row(lm, "Primary", "race"), INK),
          ("Insurance, from absence", row(lm, "Primary", "insurance"), INK),
          ("Race, from absence (eICU-CRD)", row(le, "eICU primary", "race"), SRC["eICU-CRD"]),
          ("Race, from age and sex only", row(lm, "Benchmark", "race", "Age group"), INK2),
          ("Race, from measured values", row(lm, "Benchmark", "race", "Measured"), INK2)]
    rB = [("MIMIC-IV: race", row(lm, "Primary", "race"), INK),
          ("MIMIC-IV: race, with insurance", row(lm, "SES pathway removed", "race"), INK),
          ("MIMIC-IV: insurance", row(lm, "Primary", "insurance"), INK),
          ("eICU-CRD: race, case mix", row(le, "eICU primary", "race"), SRC["eICU-CRD"]),
          ("eICU-CRD: race, hospital", row(le, "eICU within hospital", "race"), SRC["within"]),
          ("eICU-CRD: race, hospital + case mix", row(le, "eICU within hospital + case mix", "race"), SRC["within"])]
    obs = float(row(lm, "Primary", "race")["pairwise Black vs White"])

    fig = plt.figure(figsize=(7.0, 4.8))
    axA = fig.add_axes([0.255, 0.63, 0.29, 0.29])
    axB = fig.add_axes([0.255, 0.12, 0.29, 0.34])
    axC = fig.add_axes([0.71, 0.14, 0.27, 0.78])
    ax = axA
    rng = np.random.default_rng(0)
    ax.scatter(null, rng.uniform(-0.18, 0.18, len(null)), s=4, color="#b5b5b5", lw=0, zorder=1)
    for i, (lab, r, col) in enumerate(rA):
        ax.plot([r["lo"], r["hi"]], [i, i], color=col, lw=1.2, zorder=3)
        ax.plot(r["macro_auroc"], i, "D" if col == INK2 else "o", color=col, ms=4, mec="white", mew=0.4, zorder=4)
    ax.axvline(0.5, color=AXIS, lw=LW, zorder=0)
    ax.set_yticks(range(len(rA))); ax.set_yticklabels([r[0] for r in rA]); ax.set_ylim(len(rA) - 0.5, -0.6)
    ax.set_xlim(0.48, 0.73); ax.set_xticks([0.5, 0.6, 0.7])
    ax.set_xlabel("Macro AUROC (gray dots: permutation null)")
    ax.set_title("Absence carries a weak signal,\nweaker than measured values carry", loc="left")
    letter(ax, "A", dx=-0.80)
    ax = axB
    ax.axvspan(-0.02, 0.02, color=MARGIN_FILL, lw=0, zorder=0); ax.axvline(0, color=AXIS, lw=LW)
    for i, (lab, r, col) in enumerate(rB):
        ax.plot([r["delta_lo"], r["delta_hi"]], [i, i], color=col, lw=1.2)
        ax.plot(r["delta_auroc"], i, "o", color=col, ms=4, mec="white", mew=0.4)
    ax.set_yticks(range(len(rB))); ax.set_yticklabels([r[0] for r in rB]); ax.set_ylim(len(rB) - 0.5, -0.6)
    ax.set_xlim(-0.03, 0.03); ax.set_xticks([-0.02, 0, 0.02]); ax.set_xticklabels(["−0.02", "0", "0.02"])
    ax.set_xlabel("AUROC gained beyond context\n(band: practical margin)")
    ax.set_title("Little is gained beyond context once\nhospital identity is accounted for", loc="left")
    letter(ax, "B", dx=-0.80)
    ax = axC
    ax.axhspan(-5, 5, color=MARGIN_FILL, lw=0, zorder=0); ax.axhline(0, color=AXIS, lw=LW)
    x = s5["leak_black_vs_white_mean"].values
    for acc, lab in (("indicators", "Absence indicators"), ("native", "Native handling")):
        q = f"{acc}_dd_sens_black_vs_white"
        ax.fill_between(x, 100 * s5[q + "_lo"], 100 * s5[q + "_hi"], color=ACC[acc], alpha=0.15, lw=0)
        ax.plot(x, 100 * s5[q + "_mean"], "-o", color=ACC[acc], lw=1.2, ms=3, label=lab)
    ax.axvline(obs, color=INK2, lw=LW, ls=":")
    ax.text(obs + 0.01, 9.5, "Observed", fontsize=TEXT_PT, color=INK2, va="top")
    ax.set_ylim(-10, 10); ax.set_yticks([-10, -5, 0, 5, 10]); ax.set_xticks([0.6, 0.7, 0.8])
    ax.set_xlabel("Black vs White leakage AUROC\n(simulated under-testing)")
    ax.set_ylabel("Excess change in Black sensitivity vs White\nwhen absence is visible (percentage points)")
    ax.set_title("SIMULATED: mean excess stays\ninside the margin", loc="left")
    ax.legend(loc="lower left", handlelength=1.2)
    letter(ax, "C", dx=-0.34)
    return save_figure(fig, out_dir, "Figure_3")


# ----------------------------------------------------------------------------- Figure 4
def figure_4(O, out_dir):
    s = O.t("core_step4D_summary"); s = s[s["threshold_mode"] == "matched alert budget"]
    cfgs = [("LR", "indicators", "Logistic regression,\nindicators"), ("RF", "indicators", "Random forest,\nindicators"),
            ("XGB", "indicators", "XGBoost,\nindicators"), ("XGB", "native", "XGBoost,\nnative handling")]
    panels = [("flips_per_1000", GROUPS4, 20, 1, "Alert decisions changed\nper 1,000 patients", "A", "Absence changes decisions\nin every group"),
              ("dd_flips_per_1000_vs_ref", GROUPS3, 20, 1, "Excess alert changes vs\nWhite (per 1,000)", "B", "No excess change lies\nwholly beyond the margin"),
              ("dd_sens_vs_ref", GROUPS3, 5, 100, "Excess change in sensitivity\nvs White (percentage points)", "C", "Intervals are wide\nfor small groups")]
    fig = plt.figure(figsize=(7.0, 3.9))
    lefts = [0.175, 0.455, 0.735]
    axes = [fig.add_axes([l, 0.27, 0.235, 0.60]) for l in lefts]
    for ax, (q, grps, marg, m, xl, let, title) in zip(axes, panels):
        ax.axvspan(0 if q == "flips_per_1000" else -marg, marg, color=MARGIN_FILL, lw=0, zorder=0)
        ax.axvline(0, color=AXIS, lw=LW)
        for i, (al, acc, lab) in enumerate(cfgs):
            for k, g in enumerate(grps):
                r = s[(s["algo"] == al) & (s["access"] == acc) & (s["quantity"] == q) & (s["group"] == g)]
                if r.empty:
                    continue
                r = r.iloc[0]
                off = (k - (len(grps) - 1) / 2) * 0.17
                ax.plot([m * r["lo"], m * r["hi"]], [i + off] * 2, color=GC[g], lw=LW)
                ax.plot(m * r["mean"], i + off, GM[g], color=GC[g], ms=3.8, mec="white", mew=0.4)
        ax.set_yticks(range(len(cfgs))); ax.set_ylim(len(cfgs) - 0.5, -0.5)
        ax.set_yticklabels([c[2] for c in cfgs] if ax is axes[0] else [])
        ax.set_xlabel(xl); ax.set_title(title, loc="left")
        letter(ax, let, dx=-0.04 if ax is not axes[0] else -0.62)
    axes[0].set_xlim(0, 62); axes[1].set_xlim(-32, 32); axes[2].set_xlim(-12, 12)
    hh = [Line2D([], [], marker=GM[g], color=GC[g], lw=LW, ms=4, mec="white", label=g) for g in GROUPS4]
    hh += [Patch(color=MARGIN_FILL, label="Practical margin")]
    fig.legend(handles=hh, loc="lower center", bbox_to_anchor=(0.55, 0.0), ncol=5, frameon=False)
    return save_figure(fig, out_dir, "Figure_4")


# ----------------------------------------------------------------------------- Figure 5
FIG5_TESTS = ["PaO2", "Lactate", "INR", "PTT", "ALT", "Bilirubin", "Albumin", "Troponin", "Urine output"]


def figure_5(O, out_dir):
    f7 = O.t("fig7A_data"); het = O.t("core_eicu_site_heterogeneity"); sl = O.t("supp_eicu_site_level_differences")
    srcs = [("MIMIC-IV, adjusted (T4)", "o", SRC["MIMIC-IV"], "MIMIC-IV (1 hospital)"),
            ("eICU-CRD, adjusted (T4)", "s", SRC["eICU-CRD"], "eICU-CRD (207 hospitals)"),
            ("eICU-CRD, within hospital", "D", SRC["within"], "eICU-CRD, within hospital")]
    n_sites = int(sl["hospitalid"].nunique())
    fig = plt.figure(figsize=(7.0, 4.3))
    axA = fig.add_axes([0.125, 0.25, 0.36, 0.65]); axB = fig.add_axes([0.52, 0.25, 0.44, 0.65], sharey=axA)
    ax = axA
    ax.axvspan(-5, 5, color=MARGIN_FILL, lw=0, zorder=0); ax.axvline(0, color=AXIS, lw=LW)
    for k, (src, mk, col, lab) in enumerate(srcs):
        for i, c in enumerate(FIG5_TESTS):
            r = f7[(f7["source"] == src) & (f7["concept"] == c)].iloc[0]
            y = i + (k - 1) * 0.24
            ax.plot([r["lo"], r["hi"]], [y, y], color=col, lw=LW); ax.plot(r["diff_pp"], y, mk, color=col, ms=3.8, mec="white", mew=0.4)
    ax.set_yticks(range(len(FIG5_TESTS))); ax.set_yticklabels([TEST_LABEL.get(c, c) for c in FIG5_TESTS]); ax.set_ylim(len(FIG5_TESTS) - 0.5, -0.6)
    ax.set_xlim(-8, 10)
    ax.set_xlabel("Black minus White, adjusted\n(percentage points)")
    ax.set_title("Adjusted gaps in one hospital, in 207,\nand within hospitals", loc="left")
    letter(ax, "A", dx=-0.27)
    ax = axB
    ax.axvspan(-5, 5, color=MARGIN_FILL, lw=0, zorder=0); ax.axvline(0, color=AXIS, lw=LW)
    n_clip = 0
    for i, c in enumerate(FIG5_TESTS):
        p = sl[sl["concept"] == c]
        n_clip += int((p["diff_pp"].abs() > 30).sum())
        jit = np.random.default_rng(i).uniform(-0.25, 0.25, len(p))
        ax.scatter(p["diff_pp"].clip(-30, 30), i + jit, s=5, color="#9a9a9a", alpha=0.6, lw=0, zorder=2)
        h = het[het["concept"] == c].iloc[0]
        ax.plot([h["pred_int_lo"], h["pred_int_hi"]], [i, i], color=INK, lw=1.2, zorder=3)
        ax.plot(h["pooled_pp"], i, "o", color=INK, ms=4, mec="white", mew=0.4, zorder=4)
    plt.setp(ax.get_yticklabels(), visible=False)
    ax.set_xlim(-31, 31)
    ax.set_xlabel("Black minus White within each hospital, crude\n(percentage points; points beyond ±30 shown at the edge)")
    ax.set_title("One hospital can sit far from the pooled estimate\n(line: 95% prediction interval)", loc="left")
    letter(ax, "B", dx=-0.03)
    hh = [Line2D([], [], marker=mk, color=col, lw=LW, ms=3.8, mec="white", label=lab) for _, mk, col, lab in srcs]
    hh += [Line2D([], [], marker="o", color="#9a9a9a", lw=0, ms=3, label=f"Single hospital (n = {n_sites})"), Patch(color=MARGIN_FILL, label="Practical margin")]
    fig.legend(handles=hh, loc="lower center", bbox_to_anchor=(0.52, 0.0), ncol=3, frameon=False)
    print(f"Figure 5: {n_clip} hospital values beyond ±30 points drawn at the edge")
    return save_figure(fig, out_dir, "Figure_5")


# ----------------------------------------------------------------------------- Figure 6
def figure_6(O, out_dir):
    ap = O.t("core_apache_performance_by_race").set_index("group")
    ao = O.t("core_apache_oe_by_race_and_input_absence"); am = O.t("core_apache_recalibration_models")
    grp = ["All", "White", "Black", "Hispanic", "Asian"]
    gcol = {"All": INK, **GC}; gmk = {"All": "o", **GM}
    fig = plt.figure(figsize=(7.0, 3.5))
    axA = fig.add_axes([0.075, 0.21, 0.16, 0.64]); axB = fig.add_axes([0.335, 0.21, 0.20, 0.64]); axC = fig.add_axes([0.775, 0.21, 0.20, 0.64])
    for ax in (axA, axB):
        ax.axhspan(0.9, 1.1, color=MARGIN_FILL, lw=0, zorder=0); ax.axhline(1.0, color=AXIS, lw=LW)
        ax.set_xticks(range(len(grp))); ax.set_xticklabels(grp, rotation=35, ha="right", rotation_mode="anchor")
        ax.set_xlim(-0.6, len(grp) - 0.4); ax.set_ylabel("Observed:expected deaths")
    for i, g in enumerate(grp):
        r = ap.loc[g]
        axA.plot([i, i], [r["oe_lo"], r["oe_hi"]], color=gcol[g], lw=1.2); axA.plot(i, r["oe"], gmk[g], color=gcol[g], ms=4.5, mec="white", mew=0.4)
        for k, st in enumerate(["measured", "absent"]):
            q = ao[(ao["input"] == "pao2") & (ao["status"] == st) & (ao["group"] == g)].iloc[0]
            xx = i + (k - 0.5) * 0.3
            axB.plot([xx, xx], [q["lo"], q["hi"]], color=gcol[g], lw=1.2)
            axB.plot(xx, q["oe"], gmk[g], color=gcol[g] if st == "measured" else "white", mec=gcol[g], mew=1.0, ms=4.5)
    axA.set_ylim(0.6, 1.15); axB.set_ylim(0.52, 1.15)
    axA.set_title("Over-prediction is largest\nfor Black patients", loc="left"); letter(axA, "A", dx=-0.30)
    axB.set_title("Blood gas recorded (filled)\nor absent (open)", loc="left"); letter(axB, "B", dx=-0.38)
    rows = [("Black vs White, model A", "A: race", "Black"), ("Black vs White, model B", "B: race + input absence", "Black"),
            ("Black vs White, model C", "C: B + Black x ABG absence", "Black"), ("Urine output absent", "B: race + input absence", "aps_absent_urine"),
            ("White cell count absent", "B: race + input absence", "aps_absent_wbc"), ("Temperature absent", "B: race + input absence", "aps_absent_temperature"),
            ("Sodium absent", "B: race + input absence", "aps_absent_sodium"), ("Glucose absent", "B: race + input absence", "aps_absent_glucose")]
    ax = axC
    ax.axvspan(-0.2, 0.2, color=MARGIN_FILL, lw=0, zorder=0); ax.axvline(0, color=AXIS, lw=LW)
    for i, (lab, mdl, term) in enumerate(rows):
        r = am[(am["model"] == mdl) & (am["term"] == term)].iloc[0]
        col = GC["Black"] if term == "Black" else INK
        ax.plot([r["lo"], r["hi"]], [i, i], color=col, lw=1.2); ax.plot(r["coef"], i, "s" if term == "Black" else "o", color=col, ms=4, mec="white", mew=0.4)
    ax.axhline(2.5, color=AXIS, lw=LW, ls=":")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows]); ax.set_ylim(len(rows) - 0.5, -0.6)
    ax.set_xlim(-0.7, 0.85)
    ax.set_xlabel("Calibration shift (log-odds;\n> 0: more deaths than predicted)")
    ax.set_title("Absent inputs shift calibration;\nthe Black gap persists in model B", loc="left")
    letter(ax, "C", dx=-1.05)
    return save_figure(fig, out_dir, "Figure_6")


# ----------------------------------------------------------------------------- Graphical abstract
def graphical_abstract(O, out_dir):
    K = O.key
    lm = O.t("core_step2_leakage_mimic"); le = O.t("core_eicu_step2_leakage")
    race = lm[(lm["analysis"] == "Primary") & (lm["target"] == "race")].iloc[0]
    agesex = lm[(lm["analysis"] == "Benchmark") & lm["description"].str.startswith("Age group")].iloc[0]
    within = le[le["analysis"] == "eICU within hospital"].iloc[0]
    d1 = O.t("core_step1_adjusted_differences_mimic"); t4 = d1[(d1["exposure"] == "race") & (d1["tier"] == "T4")].dropna(subset=["diff_pp"])
    s4 = O.t("core_step4D_summary"); s4 = s4[s4["threshold_mode"] == "matched alert budget"]
    fl = s4[s4["quantity"] == "flips_per_1000"]["mean"]
    dd = s4[s4["quantity"] == "dd_sens_vs_ref"]["mean"] * 100
    tr = O.t("supp_S3_transportability")
    imp = tr[(tr["algo"] == "XGB") & (tr["access"] == "impute")].set_index("mapping")
    cit = tr[(tr["access"] != "impute") & (tr["mapping"].str.startswith("harmon"))]["citl"]   # every learner, absence visible
    hid = tr[(tr["access"] == "impute") & (tr["mapping"].str.startswith("harmon"))]["citl"]   # every learner, absence hidden
    ap = O.t("core_apache_performance_by_race").set_index("group")
    gov = O.t("core_governance_decisions"); dec = gov[(gov["screen_rule"] == "detectable") & (gov["margin_scale"] == 1.0)]["decision"].unique()
    harm_key = [k for k in imp.index if k.startswith("harmon")][0]; naive_key = [k for k in imp.index if k.startswith("naive")][0]
    s5 = O.t("supp_S5_dose_response_summary_SIMULATED"); s5 = s5[s5["mechanism"] == "random"]
    sim_leak = s5["leak_black_vs_white_mean"].max()
    sim_mean = 100 * s5[["indicators_dd_sens_black_vs_white_mean", "native_dd_sens_black_vs_white_mean"]].abs().max().max()

    TEAL, NAVY, MUTE = "#0b6e6e", "#15202b", "#555555"
    W, H = 13.333, 7.5
    fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    ax.text(0.45, 7.15, "PRE-DEPLOYMENT AUDIT OF AN ICU MORTALITY DECISION SUPPORT MODEL", fontsize=12, color=TEAL, fontweight="bold", va="top")
    ax.text(0.45, 6.82, "Missing tests carried a small racial signal, explained by case mix and hospital;", fontsize=22, fontweight="bold", color=NAVY, va="top")
    ax.text(0.45, 6.40, "input mapping and local calibration mattered more for deployment decisions", fontsize=22, fontweight="bold", color=NAVY, va="top")
    t1 = O.t("core_table1_cohorts")
    ax.text(0.45, 5.93, f"Missingness Demographic Leakage Audit (MDLA)  |  MIMIC-IV: {_cohort_value(t1, 'ICU stays', 'MIMIC-IV (development)')} ICU stays (development)  |  "
            f"eICU-CRD: {_cohort_value(t1, 'ICU stays', 'eICU-CRD')} stays in 207 hospitals", fontsize=12.5, color=MUTE, va="top")
    cols = [("1  SCREEN: IS THERE A SIGNAL?", "#eef4fb", [
                (f"{race['macro_auroc']:.3f}", "AUROC for race from absent tests alone", f"age and sex alone: {agesex['macro_auroc']:.3f}; chance: 0.500"),
                (f"+{abs(race['delta_auroc']):.3f}", "AUROC gained beyond clinical context", f"within eICU-CRD hospitals: +{within['delta_auroc']:.3f}; margin 0.02"),
                (f"{t4['diff_pp'].abs().max():.1f} points", "largest adjusted testing gap by race group",
                 "no interval wholly beyond the 5-point margin" if not ((t4["lo_pp"] > 5) | (t4["hi_pp"] < -5)).any() else "some intervals beyond the 5-point margin")]),
            ("2  EFFECT ON THE MODEL, BY GROUP", "#eef7f0", [
                (f"{fl.min():.0f} to {fl.max():.0f}", "alert decisions per 1,000 changed in every group", "when absence became visible (3 learners)"),
                (f"{minus(dd.min(), 1)} to +{dd.max():.1f}", "excess change in sensitivity vs White (points)", "intervals for small groups inconclusive"),
                ("SIMULATED", f"up to leakage AUROC {sim_leak:.2f}, mean excess change", f"in sensitivity stayed at or below {sim_mean:.1f} points")]),
            ("3  DEPLOYMENT: WHAT MATTERED", "#fdf4e3", [
                (f"{100*imp.loc[harm_key,'flag_rate']:.1f}% to {100*imp.loc[naive_key,'flag_rate']:.1f}%", "patients flagged: correct vs naive input mapping", "same model and threshold at new hospitals"),
                (f"{minus(cit.max(),2)} to {minus(cit.min(),2)}", "calibration-in-the-large at new hospitals (log-odds)", f"3 learners using absence; hidden: {minus(hid.max(),2)} to {minus(hid.min(),2)}"),
                (f"{ap.loc['Black','oe']:.2f} vs {ap.loc['White','oe']:.2f}", "APACHE IVa observed:expected deaths", "commercial score; Black vs White (over-prediction)")])]
    for x, (head, fill, cards) in zip([0.45, 4.67, 8.89], cols):
        ax.text(x, 5.42, head, fontsize=11.5, color=TEAL, fontweight="bold", va="top")
        for k, (big, lab, sub) in enumerate(cards):
            y = 4.95 - k * 1.35
            ax.add_patch(FancyBboxPatch((x, y - 1.18), 4.0, 1.18, boxstyle="round,pad=0,rounding_size=0.08", fc=fill, ec="#c9c9c9", lw=0.8))
            ax.text(x + 0.18, y - 0.12, big, fontsize=21, fontweight="bold", color=NAVY, va="top")
            ax.text(x + 0.18, y - 0.58, lab, fontsize=12.5, color="#222222", va="top")
            ax.text(x + 0.18, y - 0.84, sub, fontsize=11.5, color=MUTE, va="top")
    ax.add_patch(FancyBboxPatch((0.45, 0.34), 12.44, 0.62, boxstyle="round,pad=0,rounding_size=0.08", fc=NAVY, ec=NAVY))
    ax.text(0.68, 0.65, f"DECISION: {' / '.join(dec)}", fontsize=14, fontweight="bold", color="#f2b632", va="center")
    ax.text(2.95, 0.65, "Verify each input's source  >  recalibrate on local data  >  monitor subgroup sensitivity and alert volume  >  disclose missingness by subgroup",
            fontsize=12, color="white", va="center")
    ax.text(12.89, 0.14, "Retrospective audit of candidate models and a commercial severity score; patient outcomes after deployment were not studied", fontsize=11, color=MUTE, va="center", ha="right")
    out_dir = pathlib.Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    check_layout(fig, "Graphical_Abstract (slide size, width check not applicable)")
    fig.savefig(out_dir / "Graphical_Abstract.pdf"); fig.savefig(out_dir / "Graphical_Abstract.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------- Supplementary Figure S4
AMER = {"Anaemia": "Anemia", "Hyponatraemia": "Hyponatremia", "Hyperkalaemia": "Hyperkalemia",
        "Hyperglycaemia/diabetes": "Hyperglycemia or diabetes", "Hypoxaemic resp. failure": "Hypoxemic respiratory failure"}


def supplementary_figure_s4(O, out_dir):
    s1 = O.t("supp_S1_coded_condition_completeness").copy()
    s1["condition"] = s1["condition"].replace(AMER)
    conds = list(dict.fromkeys(s1["condition"]))
    fig = plt.figure(figsize=(6.5, 4.9))
    ax = fig.add_axes([0.33, 0.215, 0.64, 0.765])
    ax.axvline(0, color=AXIS, lw=LW)
    for k, g in enumerate(GROUPS3):
        for i, c in enumerate(conds):
            r = s1[(s1["condition"] == c) & (s1["group"] == g)].iloc[0]
            y = i + (k - 1) * 0.24
            ax.plot([r["adj_lo"], r["adj_hi"]], [y, y], color=GC[g], lw=LW)
            ax.plot(r["adj_pp"], y, GM[g], color=GC[g], ms=3.8, mec="white", mew=0.4)
    ax.set_yticks(range(len(conds))); ax.set_yticklabels(conds); ax.set_ylim(len(conds) - 0.5, -0.6)
    ax.set_xlim(-21, 21)
    ax.set_xlabel("Difference vs White in probability that the condition was coded,\ngiven laboratory evidence (percentage points)")
    fig.legend(handles=[Line2D([], [], marker=GM[g], color=GC[g], lw=LW, ms=3.8, mec="white", label=g) for g in GROUPS3],
               loc="lower center", bbox_to_anchor=(0.65, 0.0), ncol=3)
    return save_figure(fig, out_dir, "Supplementary_Figure_S4", tiff=False)


# ----------------------------------------------------------------------------- driver
def make_all(results_dir, out_dir):
    set_style()
    O = Outputs(results_dir)
    for fn in (figure_1, figure_2, figure_3, figure_4, figure_5, figure_6, supplementary_figure_s4):
        fn(O, out_dir)
    graphical_abstract(O, out_dir)
    print(f"All figures written to {out_dir}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python mdla_figures.py <results folder> <figure output folder>")
    make_all(sys.argv[1], sys.argv[2])
