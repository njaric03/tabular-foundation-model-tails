# -*- coding: utf-8 -*-
"""Verdicts of rules M0 to M4 and N0 to N2 of 25.12.2026: the large-extreme law for several
rows on TabICLv2, and on TabPFN and TabDPT.

Reads the outputs of `run/large_extreme_rows.sh` and `run/large_extreme_rows_others.sh`. Written with the rules, before any of
the runs; a file that is not there yet is skipped.

    python -m analysis.large_extreme_rows
"""
import pandas as pd

from analysis.confirm_ensemble_log import verdict
from common import paths, tables

TAGS = ["q50", "q90", "q99", "q999"]
UPPER = TAGS[1:]
GROUP = ["xi", "rows", "pattern"]
NEED, NEED_PROFILE = 9, 8
# Rule M4: the rows at which D must be small (a) and large (b), by level.
SMALL = {"q99": [1, 2, 5], "q90": [1, 2, 5, 10, 20, 50]}
LARGE = {"q999": [10, 20, 50, 100, 200], "q99": [100, 200]}


def load(name):
    path = paths.result(f"h2_leverage/{name}")
    if not path.exists():
        print(f"{name}: not there yet")
        return None
    print(f"\n{name}")
    return tables.ok_rows(pd.read_csv(path))


def groups(d, ok):
    """Whether every group reaches the needed count, and the weakest groups as text."""
    by = ok.groupby([d[c] for c in GROUP]).sum()
    worst = ", ".join(f"{k}: {int(v)}" for k, v in by.sort_values().head(3).items())
    return bool((by >= NEED).all()), f"{int((by >= NEED).sum())} of {len(by)} groups; weakest {worst}"


MASS = {"equal": lambda k: k, "graded": lambda k: (k + 1) / 2, "signs": lambda k: k}


def law(name, suffix, letter="M", slope=UPPER, level=TAGS):
    """Rules 0 to 2 for one file. The letter N judges the gap as a share of D at the two
    upper levels, and takes the levels of the other two rules from the caller."""
    d = load(name)
    if d is None:
        return
    if letter == "M":
        gap = float(d[[f"gap_{t}" for t in TAGS]].max().max())
        verdict("M0" + suffix, gap <= 1e-2, f"largest gap {gap:.1e}")
    else:
        unit = d.apply(lambda r: MASS[r.pattern](r.rows) / (r.n_train + r.rows), axis=1)
        gap = float(max((d[f"gap_{t}"] * unit / d[f"d_{t}"].abs()).max() for t in TAGS[2:]))
        verdict("N0" + suffix, gap <= 0.02, f"largest gap over |D| at 0.99 and 0.999: {gap:.1e}")
    fit = d[[f"fit_{t}" for t in slope]]
    ok = (((fit >= 0.9) & (fit <= 1.1)).all(axis=1)
          & (d[[f"corr_{t}" for t in slope]] >= 0.99).all(axis=1))
    verdict(letter + "1" + suffix, *groups(d, ok))
    ok = (d[[f"err_{t}" for t in level]] <= 0.05).all(axis=1)
    verdict(letter + "2" + suffix, *groups(d, ok))
    cols = [f"{s}_{t}" for s in ("d", "c", "fit", "corr", "err", "err0") for t in TAGS]
    print(d.groupby(["rows", "pattern"])[cols].median().T.round(5).to_string())
    print("range over all cells:")
    print(d[[c for c in cols if c[0] in "fe"] + [f"corr_{t}" for t in TAGS]]
          .agg(["min", "max"]).T.round(4).to_string())


def profile(name="large_extreme_profile.csv", judged=True):
    d = load(name)
    if d is None:
        return
    if not judged:
        print(d.groupby("rows")[["share"] + [f"d_{t}" for t in TAGS]].median().to_string())
        return
    wide = {t: d.pivot(index="seed", columns="rows", values=f"d_{t}") for t in TAGS}
    small = pd.concat([wide[t][SMALL[t]].le(0.05).all(axis=1) for t in SMALL], axis=1).all(axis=1)
    large = pd.concat([wide[t][LARGE[t]].ge(0.5).all(axis=1) for t in LARGE], axis=1).all(axis=1)
    rises = pd.concat([wide[t].diff(axis=1).iloc[:, 1:].ge(0).all(axis=1) for t in UPPER],
                      axis=1).all(axis=1)
    for letter, ok, what in (("a", small, "small below a third of the share"),
                             ("b", large, "large above three times the share"),
                             ("c", rises, "does not fall with k")):
        verdict("M4" + letter, int(ok.sum()) >= NEED_PROFILE, f"{what}: {int(ok.sum())} of {len(ok)} seeds")
    print("D, median over seeds (smallest to largest seed below):")
    print(d.groupby("rows")[["share"] + [f"d_{t}" for t in TAGS]].median().to_string())
    print(d.groupby("rows")[[f"d_{t}" for t in TAGS]].agg(["min", "max"]).to_string())


def main():
    law("large_extreme_rows_tabicl_nest1.csv", "")
    law("large_extreme_rows_tabicl_nest8.csv", "/8")
    profile()
    # Rules N0 to N2 of 25.12.2026 on the other models.
    for m in ("TabPFN-V3", "TabPFN-v3.5"):
        law(f"large_extreme_rows_{m}_nest1.csv", "", "N")
        law(f"large_extreme_rows_{m}_nest8.csv", "/8", "N")
        profile(f"large_extreme_profile_{m}.csv", judged=False)
    law("large_extreme_rows_tabdpt.csv", "", "N", slope=TAGS[2:], level=TAGS[2:])
    profile("large_extreme_profile_tabdpt.csv", judged=False)


if __name__ == "__main__":
    main()
