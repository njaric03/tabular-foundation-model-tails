# -*- coding: utf-8 -*-
"""Verdicts of rules K0 to K3 of 24.12.2026: the compression and the row apart.

Reads the outputs of `run/compression.sh`. Written with the rules, before any of the
runs; a file that is not there yet is skipped.

    python -m analysis.compression
"""
import pandas as pd

from analysis.confirm_ensemble_log import verdict
from common import paths, tables

KEY = ["xi", "dose", "seed"]
JUDGED_XI, JUDGED_DOSES = [0.7, 0.9], [20.0, 50.0]
NEED = 8


def counts(w, ok):
    by = ok.groupby([w.xi, w.dose]).agg(["sum", "size"])
    text = ", ".join(f"xi {xi} shift {dose:g}: {int(r['sum'])} of {int(r['size'])}"
                     for (xi, dose), r in by.iterrows())
    return text, bool((by["sum"] >= NEED).all())


def rules(name, suffix):
    path = paths.result(f"h2_leverage/{name}")
    if not path.exists():
        print(f"{name}: not there yet")
        return
    print(f"\n{name}")
    d = tables.ok_rows(pd.read_csv(path))
    verdict("K0" + suffix, d.check.max() <= 1e-3, f"largest relative gap {d.check.max():.1e}")

    for level in ("q50", "q99", "q999"):
        print(f"     r_{level}, median over seeds:")
        print(d.pivot_table(index=["xi", "dose"], columns="arm", values=f"r_{level}",
                            aggfunc="median").round(3).to_string())

    w = d.pivot(index=KEY, columns="arm", values="r_q99").reset_index()
    w = w[w.xi.isin(JUDGED_XI) & w.dose.isin(JUDGED_DOSES)]
    share = w.compressed / w.both
    text, ok = counts(w, (share >= 0.5) & (share <= 1.5))
    verdict("K1" + suffix, ok, text)
    print(f"     compressed over both at 0.99, median {share.median():.2f}, "
          f"from {share.min():.2f} to {share.max():.2f}")
    text, ok = counts(w, w.row.abs() <= w.both.abs() / 2)
    verdict("K2" + suffix, ok, text)
    part = w.row / w.both
    print(f"     row over both at 0.99, median {part.median():.2f}, "
          f"from {part.min():.2f} to {part.max():.2f}")


def main():
    rules("compression_tabicl_nest1.csv", "")
    rules("compression_tabicl_nest8.csv", "/8")


if __name__ == "__main__":
    main()
