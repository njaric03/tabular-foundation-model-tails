# -*- coding: utf-8 -*-
"""How large can the loss of the log be once its quantiles are bounded? No model is run.

Post hoc, 25.12.2026, no prediction. On the five insurance tables the log sometimes returns a
value far beyond the context. For any forecast q >= 0, any bound B taken from the context and
q' = min(q, B) the pinball loss obeys, row by row,

    y <= B:   loss(q') <= loss(q)
    y > B:    loss(q') <= loss(q) + tau (y - B)
    always:   loss(q') <= max(tau y, (1 - tau) B)

The stored losses of `unit_error_confirm.py` and the targets of its draws therefore limit the
loss of the bounded log for every context. The limit holds for every model and is loose: the
measured loss can be far below it. The bound is `transforms.log_bound("ten")`.

    python -m analysis.log_bound_limit
"""
import numpy as np
import pandas as pd

from common import datasets, paths, tables, transforms
from experiments.h3_repair import unit_error_confirm as confirm

FILES = {"TabPFN-V3 x1": ("unit_error_confirm_log.csv", "TabPFN-V3"),
         "TabPFN-V3 x8": ("unit_error_confirm_nest8.csv", "TabPFN-V3"),
         "TabPFN-v3.5 x1": ("unit_error_confirm_tabpfn35_nest1_fp32.csv", "TabPFN-v3.5"),
         "TabPFN-v3.5 x8": ("unit_error_confirm_tabpfn35_nest8_fp32.csv", "TabPFN-v3.5"),
         "TabICLv2 x1": ("unit_error_confirm_log.csv", "TabICLv2"),
         "GBM": ("unit_error_confirm_log.csv", "GBM")}
KEY = ["dataset", "repeat", "context"]
LEVELS = {"99": 0.99, "999": 0.999}


def limits():
    """Per context and level: the mean of the third line above and of tau (y - B)+."""
    rows = []
    for name in confirm.DATASETS:
        _, y = datasets.load(name, positive_only=True)
        for r, (idx, visible, random, _) in enumerate(confirm.draws(y)):
            y_test = y[idx[confirm.N_FIT:]]
            for context, row in (("clean", None), ("visible", visible), ("random", random)):
                if row == -1:
                    continue
                y_fit = y[idx[:confirm.N_FIT]].copy()
                if row is not None:
                    y_fit[row] *= confirm.FACTOR
                b = transforms.log_bound("ten", y_fit)
                for t, tau in LEVELS.items():
                    rows.append((name, r, context, t,
                                 np.maximum(tau * y_test, (1 - tau) * b).mean(),
                                 tau * np.maximum(y_test - b, 0).mean()))
    return pd.DataFrame(rows, columns=[*KEY, "level", "worst", "extra"]).set_index([*KEY, "level"])


def main():
    lim = limits()
    for label, (file, model) in FILES.items():
        d = tables.ok_rows(pd.read_csv(paths.ROOT / "results" / "h3_repair" / file))
        d = d[(d.model == model) & d.arm.isin(["raw", "log"])]
        print(f"\n=== {label} ===")
        for t in LEVELS:
            w = d.pivot(index=KEY, columns="arm", values=f"pb{t}")
            m = lim.xs(t, level="level").reindex(w.index)
            top = np.minimum(m.worst, w["log"] + m.extra)
            for what, v in (("measured, no bound", w["log"]), ("limit with the bound", top)):
                ratio = v / w.raw
                by = v.groupby("dataset").mean() / w.raw.groupby("dataset").mean()
                print(f"0.{t:<4}{what:>21}: over 10x raw in {(ratio > 10).sum():>2} of {len(w)}, "
                      f"largest {ratio.max():.3g}x; mean over raw by table "
                      + ", ".join(f"{k} {x:.3g}" for k, x in by.items()))


if __name__ == "__main__":
    main()
