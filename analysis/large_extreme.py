# -*- coding: utf-8 -*-
"""Verdicts of rules L0 to L4 and P0 to P3 of 24.12.2026: the large-extreme law on
TabICLv2 and on TabPFN.

Reads the outputs of `run/large_extreme.sh` and `run/large_extreme_tabpfn.sh`. Written
with the rules, before any of the runs; a file that is not there yet is skipped.

    python -m analysis.large_extreme
"""
import pandas as pd

from analysis.confirm_ensemble_log import verdict
from common import paths, tables

TAGS = ["q50", "q90", "q99", "q999"]
TABPFN = ["TabPFN-V3", "TabPFN-v3.5"]
FAR, MID = 20000.0, 50.0
BAND = (0.9, 1.1)
NEED, NEED_DIRECTION = 9, 8


def inside(d, stat):
    """Per row: the statistic lies in the band at every level."""
    cols = [f"{stat}_{t}" for t in TAGS]
    return ((d[cols] >= BAND[0]) & (d[cols] <= BAND[1])).all(axis=1)


def counts(d, ok):
    """Seeds passing per xi, as text, and whether each xi reaches the needed count."""
    by = ok.groupby(d.xi).agg(["sum", "size"])
    text = ", ".join(f"xi {xi}: {int(r['sum'])} of {int(r['size'])}" for xi, r in by.iterrows())
    return text, by


def rules(name, letter, suffix, tolerance, judged=True, direction=False):
    """Rules 0 to 2 for one file, rule 3 on the direction when asked. A file that is
    not judged prints the same lines without a verdict."""
    path = paths.result(f"h2_leverage/{name}")
    if not path.exists():
        print(f"{name}: not there yet")
        return
    print(f"\n{name}")
    say = verdict if judged else (lambda rule, ok, detail: print(f"{rule:4s} --     {detail}"))
    d = tables.ok_rows(pd.read_csv(path))
    far = d[d.dose == FAR]

    worst = float(d[[f"equiv_{t}" for t in TAGS]].max().max())
    gap = float(d[[f"gap_{t}" for t in TAGS]].max().max())
    if letter == "L":
        say("L0" + suffix, worst <= tolerance, f"largest relative gap {worst:.1e}")
        print(f"     post hoc, largest gap in units of the mean target: {gap:.1e}")
    else:
        say("P0" + suffix, gap <= tolerance, f"largest gap in units of the mean target "
                                             f"{gap:.1e}; largest relative gap {worst:.1e}")

    ok = inside(far, "slope") & (far[[f"corr_{t}" for t in TAGS]] >= 0.99).all(axis=1)
    text, by = counts(far, ok)
    say(letter + "1" + suffix, bool((by["sum"] >= NEED).all()), text)
    print("     slope over D, median over seeds:",
          far[[f"slope_{t}" for t in TAGS]].median().round(4).to_dict())

    ok = inside(far, "ratio")
    text, by = counts(far, ok)
    say(letter + "2" + suffix, bool((by["sum"] >= NEED).all()), text)
    print("     formula over q, median over seeds:",
          far[[f"ratio_{t}" for t in TAGS]].median().round(4).to_dict())

    if direction:
        heavy = d[d.xi.isin([0.7, 0.9])]
        mid, top = heavy[heavy.dose == MID], heavy[heavy.dose == FAR]
        falls, by_f = counts(mid, mid.q_q99 < mid.clean_q99)
        rises, by_r = counts(top, top.q_q99 > top.clean_q99)
        say(letter + "3", bool((by_f["sum"] >= NEED_DIRECTION).all()
                               and (by_r["sum"] >= NEED_DIRECTION).all()),
            f"below clean at {MID:g}: {falls}; above clean at {FAR:g}: {rises}")

    print("     Q(0.99) with the row over clean, median over seeds:")
    print(d.assign(r=d.q_q99 / d.clean_q99)
          .pivot_table(index="dose", columns="xi", values="r", aggfunc="median")
          .round(3).to_string())


def main():
    rules("large_extreme_tabicl_nest1.csv", "L", "", 1e-3, direction=True)
    rules("large_extreme_tabicl_nest8.csv", "L", "/8", 1e-3)
    for m in TABPFN:
        rules(f"large_extreme_{m}_nest1.csv", "P", "", 1e-3, direction=True)
        rules(f"large_extreme_{m}_nest8.csv", "P", "/8", 1e-3, judged=False)


if __name__ == "__main__":
    main()
