# -*- coding: utf-8 -*-
"""The log with an upper bound on its quantiles: the choice of the bound on the
development tables and verdicts B1 to B4 on the test tables (25.12.2026).

Reads the outputs of `run/log_guard.sh` and the stored losses of raw and clip_200 on the
same contexts. A policy's loss on a table and context is its mean pinball over the
repeats; two policies are compared by the ratio of those means per table and by its
geometric mean over the tables.

    python -m analysis.log_guard dev       which bound, by the criterion written before
    python -m analysis.log_guard test      the comparison and the verdicts
"""
import sys

import numpy as np
import pandas as pd

from analysis import arm_choice
from analysis.confirm_ensemble_log import verdict
from common import tables, transforms

DIR = arm_choice.DIR
CONTEXTS = list(arm_choice.CONTEXTS)
# From the least to the most intrusive; a tie goes to the first.
ORDER = ["ten", "max", "second", "cap"]
TIE = 0.001
CLEAN_COST = 0.005
# The bound chosen by `dev`; fixed before the test tables were fitted.
CHOSEN = "ten"
KEY = ["model", "dataset", "repeat", "context"]


def read(pattern):
    files = sorted(DIR.glob(pattern))
    return tables.ok_rows(pd.concat([pd.read_csv(f) for f in files], ignore_index=True))


def geo(num, den):
    """Geometric mean over the tables of the ratio of mean losses, per context."""
    r = num.groupby(["dataset", "context"]).mean() / den.groupby(["dataset", "context"]).mean()
    return np.exp(np.log(r).groupby("context").mean())[CONTEXTS]


def wide(d, col):
    return d.pivot_table(index=KEY, columns="arm", values=col).droplevel("model")


def dev():
    d = read("log_guard_dev_*.csv")
    d = d[d.model == "TabICLv2"]
    p99, p999 = wide(d, "pb99"), wide(d, "pb999")
    rows = []
    for kind in ORDER:
        a, b = geo(p999[f"log_{kind}"], p999.log), geo(p99[f"log_{kind}"], p99.log)
        rows.append(dict(kind=kind, score=float(np.exp(np.log(a).mean())),
                         **{f"999 {c}": a[c] for c in CONTEXTS},
                         **{f"99 {c}": b[c] for c in CONTEXTS}))
    t = pd.DataFrame(rows).set_index("kind")
    print(f"{d.dataset.nunique()} development tables, bound against the plain log\n")
    print((t - 1).map("{:+.2%}".format).to_string())
    ok = t[t["99 clean"] <= 1 + CLEAN_COST]
    near = ok[ok.score <= ok.score.min() + TIE]
    print("\nchosen:", near.index[0])


def test():
    if CHOSEN not in transforms.LOG_BOUNDS:
        raise SystemExit("choose the bound on the development tables first")
    g = read("log_guard_test_*.csv")
    stored = read("arm_choice_test_[0-9]*.csv")
    for model in sorted(g.model.unique()):
        w = {}
        for t in ("99", "999"):
            new = wide(g[g.model == model], f"pb{t}")
            old = wide(stored[stored.model == model], f"pb{t}").rename(columns={"log": "log_old"})
            w[t] = new.join(old, how="inner")
            w[t]["guard"] = w[t][f"log_{CHOSEN}"]
        n = w["99"].index.get_level_values("dataset").nunique()
        print(f"\n=== {model}, {n} tables, bound '{CHOSEN}' ===")
        same = max(float((w[t].log / w[t].log_old - 1).abs().median()) for t in w)
        print(f"log against the stored log, median relative gap {same:.1e}")
        for t in w:
            r = pd.DataFrame({f"{a}/{b}": geo(w[t][a], w[t][b]) - 1 for a, b in (
                ("log", "raw"), ("guard", "log"), ("guard", "raw"), ("guard", "clip"),
                *((f"log_{k}", "log") for k in ORDER if k != CHOSEN))})
            print(f"0.{t}, geometric mean minus one\n{r.map('{:+.1%}'.format).to_string()}")
        if model != "TabICLv2":
            continue
        a, b = geo(w["999"].guard, w["999"].log), geo(w["99"].guard, w["99"].log)
        verdict("B1", a.visible < 1 and a.clean <= 1.005,
                f"0.999, guard/log clean {a.clean - 1:+.2%}, visible {a.visible - 1:+.2%}")
        blow = {k: int((w["999"][k] > 10 * w["999"].raw).sum()) for k in ("log", "guard")}
        verdict("B2", blow["guard"] <= 3, f"contexts above ten times raw at 0.999: {blow}")
        verdict("B3", abs(b.clean - 1) <= 0.005, f"0.99 clean, guard/log {b.clean - 1:+.2%}")
        c = geo(w["999"]["guard"], w["999"]["clip"])
        verdict("B4", c.visible >= 1, f"0.999 visible, guard/clip {c.visible - 1:+.2%}, clean "
                                      f"{c.clean - 1:+.2%}")


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    dev() if sys.argv[1] == "dev" else test()
