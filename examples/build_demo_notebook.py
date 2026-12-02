"""Write avail_5min_demo.ipynb from the cells below, and (with --run) execute the same code as a script.

    python build_demo_notebook.py          # write the notebook
    python build_demo_notebook.py --run    # execute the cells top to bottom as a smoke test
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

CELLS: list[tuple[str, str]] = [
    ("markdown", """# AVAIL in five minutes

`avail-physio` asks one question of a physiological model's stress predictions: **is the model adding
information about the condition, or measuring the body better than the baseline it is compared against?**

This notebook uses synthetic data with a known answer, so you can see each quantity behave as intended."""),
    ("code", """import sys, pathlib
sys.path.insert(0, str(pathlib.Path.cwd().parent / "src"))  # use the local package without installing it
import numpy as np
from avail_physio import incremental_lift, specificity, coverage, AVAILCard"""),
    ("markdown", """## 1. A synthetic cohort

Twenty participants, 40 windows each. The condition label depends on true cardiac physiology and on an
independent outcome-related signal. The *wrist* baseline measures physiology with large error; the
*reference* (chest ECG) baseline measures it with small error. Two representations are compared:

* `Z_meas`: a better measurement of the same physiology (no extra information)
* `Z_info`: the independent outcome-related signal"""),
    ("code", """rng = np.random.default_rng(0)
n_subj, n_per = 20, 40
groups = np.repeat(np.arange(n_subj), n_per)
n = len(groups)
phys = rng.normal(0, 0.5, n_subj)[groups] + rng.normal(0, 1, n)
extra = rng.normal(0, 1, n)
labels = rng.binomial(1, 1 / (1 + np.exp(-(1.3 * phys + 1.1 * extra))))
wrist = (phys + rng.normal(0, 1.5, n))[:, None]
reference = (phys + rng.normal(0, 0.1, n))[:, None]
Z_meas = np.column_stack([phys + rng.normal(0, 0.25, n), rng.normal(0, 1, (n, 5))])
Z_info = np.column_stack([extra + rng.normal(0, 0.35, n), rng.normal(0, 1, (n, 5))])"""),
    ("markdown", """## 2. Incremental and reference-sensitive lift

`Delta_w` is lift over the wrist baseline, `Delta_r` is lift over the reference baseline, and
`M = Delta_w - Delta_r`. All are held-out log-loss differences averaged over participants."""),
    ("code", """for name, Z in [("Z_meas (better measurement)", Z_meas), ("Z_info (outcome information)", Z_info)]:
    res = incremental_lift(labels, Z, wrist, reference, groups, n_boot=2000)
    print(name)
    print("  Delta_w", res.delta_w.fmt())
    print("  Delta_r", res.delta_r.fmt())
    print("  M      ", res.M.fmt())
    print(f"  reference-sensitive share of the wrist lift: {res.reference_share:.0%}\\n")"""),
    ("markdown", """Both representations improve on the wrist baseline. Only `Z_info` keeps its lift over the reference
baseline; `Z_meas` has `M > 0` and `Delta_r` near 0, the signature of measurement improvement.

## 3. Specificity against an alternative condition

A score that depends on a condition only through heart rate separates the conditions overall, but not
once heart rate is held fixed (`auroc_cond_ow` near 0.5)."""),
    ("code", """cond = np.where(rng.random(n) < 0.5, "stress", "exertion")
hr = rng.normal(85, 8, n) + np.where(cond == "stress", 6, 0)
score = hr + rng.normal(0, 3, n)
spec = specificity(score, cond, hr[:, None], groups, target="stress")
spec.table[["comparison", "auroc_pooled", "auroc_within_mean", "auroc_cond_ow", "ess_target_participants"]].round(3)"""),
    ("markdown", "## 4. Which public datasets could test the claim?"),
    ("code", """cov = coverage(target_claim="psychological stress")
print("Requirements met by no cohort:", cov.gaps)
cov.by_cohort"""),
    ("markdown", "## 5. The AVAIL Card"),
    ("code", """res = incremental_lift(labels, Z_meas, wrist, reference, groups, n_boot=2000)
card = AVAILCard("Z_meas (synthetic)", "synthetic cohort", "label 1 vs 0", res, coverage=cov)
print(card.to_markdown())
card.to_figure();"""),
]


def notebook() -> dict:
    cells = []
    for kind, src in CELLS:
        cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell.update({"execution_count": None, "outputs": []})
        cells.append(cell)
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    (HERE / "avail_5min_demo.ipynb").write_text(json.dumps(notebook(), indent=1), encoding="utf-8")
    print("wrote avail_5min_demo.ipynb")
    if "--run" in sys.argv:
        import matplotlib
        matplotlib.use("Agg")
        ns: dict = {}
        import os
        os.chdir(HERE)
        for kind, src in CELLS:
            if kind == "code":
                exec(compile(src, "<cell>", "exec"), ns)
        print("all cells executed")
