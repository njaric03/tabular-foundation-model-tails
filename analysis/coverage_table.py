"""Table 4.1 of the thesis: coverage on a clean context, before any intervention.

From `coverage.csv` (ten public regression tables, three seeds, 3000 context rows and
6000 test rows per run, one member): the share of test outcomes below the predicted
quantile, as a median over the 30 runs, at 0.50, 0.90, 0.99 and 0.999. At 0.999 a run
expects only 6 exceedances, so that column carries the exceedances summed over all runs
beside the 180 a calibrated model would have. Writes the body of the table for \\input,
thesis/figures/tabela_pokrivenost.tex, not tracked.

    python -m analysis.coverage_table
"""
from pathlib import Path

import pandas as pd

from common import paths, tables

ROOT = Path(__file__).resolve().parents[1]
LABELS = {"TabICLv2": "TabICLv2", "TabPFN-V3": "TabPFN-3", "GBM": "GBM", "XGB": "XGBoost"}
LEVELS = ("50", "90", "99")


def num(v, digits=4):
    return f"{v:.{digits}f}".replace(".", ",")


def table(cv):
    clean = cv[cv.dose == cv.dose.min()]
    g = clean.groupby("model")
    t = pd.DataFrame({f"cov{lv}": g[f"cov{lv}"].median() for lv in LEVELS + ("999",)})
    t["above999"] = g.n_above999.sum()
    t["expected999"] = g.n_test.sum() * 0.001
    t["runs"] = g.size()
    return t.loc[[m for m in LABELS if m in t.index]]


def latex(t):
    rows = [r"\begin{tabular}{@{}l r r r r r@{}}", r"\toprule",
            r"Model & $0,50$ & $0,90$ & $0,99$ & $0,999$ & Prekoračenja na $0,999$ \\",
            f"& & & & & (očekivano {t.expected999.iloc[0]:.0f}) \\\\",
            r"\midrule"]
    for m, r in t.iterrows():
        rows.append(f"{LABELS[m]} & {num(r.cov50)} & {num(r.cov90)} & {num(r.cov99)} & "
                    f"{num(r.cov999)} & {r.above999:.0f} \\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(rows) + "\n"


def main():
    t = table(tables.ok_rows(pd.read_csv(paths.result("h1_shape_vs_scale/coverage.csv"))))
    print(t.to_string())
    out = ROOT / "thesis/figures"
    out.mkdir(parents=True, exist_ok=True)
    (out / "tabela_pokrivenost.tex").write_text(latex(t), encoding="utf-8")


if __name__ == "__main__":
    main()
