# -*- coding: utf-8 -*-
"""Verdicts of predictions L1 to L5 and N1 to N6 of 25.12.2026: designs whose features move the location
far enough that a constant forecast is wrong.

Reads the outputs of `run/log_location.sh`; written with the predictions, before any of its
runs. A unit is a seed, 20 per design, xi 0.7, clean context. `constant` is the context's
own quantile as the forecast for every row. A file that is not there yet is skipped. N1 to
N6 are for TabPFN-V3 at eight members alone and were written after the outcome of L1 to L5.

`two_step`, added after the results and with no prediction, fits a boosted tree to the median
and adds the quantile of its cross-validated residuals: the best case for a tree here, since
it assumes the constant spread these designs have. It takes about seven minutes.

    python -m analysis.log_location [two_step]
"""
import sys

import numpy as np
import pandas as pd

from analysis.confirm_ensemble_log import verdict
from common import generator, metrics, paths, tables

FOUNDATION = {"TabICLv2 x1": "TabICLv2_nest1", "TabICLv2 x8": "TabICLv2_nest8",
              "TabPFN-V3 x1": "TabPFN-V3_nest1", "TabPFN-V3 x8": "TabPFN-V3_nest8",
              "TabPFN-v3.5 x1": "TabPFN-v3.5_nest1", "TabPFN-v3.5 x8": "TabPFN-v3.5_nest8"}
TREES = {"GBM": "GBM", "GBM-tuned": "GBM-tuned", "LGBM-tuned": "LGBM-tuned"}
TUNED = ("GBM-tuned", "LGBM-tuned")
LEVELS = {"99": 0.99, "999": 0.999}
# The levels at which the constant is far from the truth, by design.
JUDGED = {"shift200": ("99",), "shift1000": ("99", "999")}
XI, ENOUGH = 0.7, 14
SEEDS = range(7000, 27000, 1000)


def load(name):
    """The model's file, or its parts when the run was split over processes."""
    folder = paths.ROOT / "results" / "h3_repair"
    files = [*folder.glob(f"log_location_{name}.csv"),
             *sorted(folder.glob(f"log_location_{name}_p?.csv"))]
    return tables.ok_rows(pd.concat([pd.read_csv(f) for f in files],
                                    ignore_index=True)) if files else None


def two_step_forecast(X, y, Xte, seed):
    """The tree's median for the test rows, and the residuals of its out-of-fold median."""
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.model_selection import KFold, cross_val_predict
    m = GradientBoostingRegressor(loss="quantile", alpha=0.5, n_estimators=500, max_depth=3,
                                  learning_rate=0.1, min_samples_leaf=20, subsample=0.7,
                                  random_state=seed)
    residuals = y - cross_val_predict(m, X, y, cv=KFold(5))
    return m.fit(X, y).predict(Xte), residuals


def reference(design, two_step=False, n_train=2000, n_test=900):
    """Gap of a reference forecast, clean context, seeds by level: the context's own quantile
    for every row, or `two_step_forecast`."""
    out = {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)           # the draws of log_scale.sample
        train = generator.covariates(n_train, rng, xi=XI)
        U = np.clip(rng.random(n_train), 1e-9, 1 - 1e-9)
        y = generator.location(design, train.lin) + metrics.gpd_quantile(U, XI)
        test = generator.covariates(n_test, rng, xi=XI)
        loc = generator.location(design, test.lin)
        centre, rest = two_step_forecast(train.X, y, test.X, seed) if two_step else (0.0, y)
        for t, a in LEVELS.items():
            e, o = (np.mean(metrics.gpd_expected_pinball(q - loc, 1.0, XI, a)
                            - a * metrics.gpd_cap_offset(1.0, XI))
                    for q in (centre + np.quantile(rest, a), loc + metrics.gpd_quantile(a, XI)))
            out[(seed, t)] = e / o - 1
    return pd.Series(out).unstack()


def wide(d, t, shift=1):
    """Seeds by (design, arm), the gap at level t, on the clean context by default."""
    d = d[d.sd_shift_target == shift]
    return d.pivot_table(index="seed", columns=["design", "arm"], values=f"gap{t}")


def best_tree(trees, design, t):
    """(name, arm, gaps by seed) of the tuned tree and arm with the lowest median gap."""
    options = [(m, a, wide(trees[m], t)[(design, a)]) for m in TUNED if m in trees
               for a in ("raw", "clip", "log")]
    return min(options, key=lambda o: o[2].median())


def against(rule, mine, other, what):
    n = int((mine < other.reindex(mine.index)).sum())
    verdict(rule, n >= ENOUGH and mine.median() < other.median(),
            f"{what}: {mine.median():.1%} against {other.median():.1%}, lower in {n} of "
            f"{len(mine)}")


def rules(d, trees, const):
    for design, levels in JUDGED.items():
        for t in levels:
            w, where = wide(d, t), f"{design} at 0.{t}"
            raw, log = w[(design, "raw")], w[(design, "log")]
            against("L1", raw, const[design][t], f"{where}, raw against the constant")
            name, arm, tree = best_tree(trees, design, t)
            against("L2" if t == "99" else "L3", raw, tree, f"{where}, raw against {name} {arm}")
            n = int((log < raw).sum())
            verdict("L4", n < ENOUGH, f"{where}, log below raw in {n} of {len(w)} "
                                      f"({log.median():.1%} against {raw.median():.1%})")


def rules_tabpfn(d, icl, trees, const):
    """N1 to N6; `icl` is TabICLv2 at eight members."""
    for design, levels in JUDGED.items():
        for t in levels:
            w, where = wide(d, t), f"{design} at 0.{t}"
            raw, log = w[(design, "raw")], w[(design, "log")]
            against("N1", raw, const[design][t], f"{where}, raw against the constant")
            name, arm, tree = best_tree(trees, design, t)
            against("N2" if t == "99" else "N3", raw, tree, f"{where}, raw against {name} {arm}")
            if t == "999":
                against("N4", log, raw, f"{where}, log against raw")
            else:
                against("N5", wide(icl, t)[(design, "raw")], raw, f"{where}, TabICLv2 x8 raw "
                                                                  "against TabPFN-V3 x8 raw")
                row = wide(d, t, shift=20)
                against("N6", row[(design, "log")], row[(design, "clip")],
                        f"{where} with the row, log against the cap")


def main():
    pd.set_option("display.width", 220)
    const = {k: reference(k) for k in JUDGED}
    print("constant, median gap:", {k: {t: f"{v[t].median():.1%}" for t in LEVELS}
                                    for k, v in const.items()})
    data = {c: d for c, n in {**FOUNDATION, **TREES}.items() if (d := load(n)) is not None}
    for c, d in data.items():
        print(f"\n=== {c}, {len(d)} cells, median gap in % ===")
        print((100 * d.pivot_table(index=["design", "sd_shift_target"], columns="arm",
                                   values=["gap99", "gap999"], aggfunc="median", sort=False)
               [["gap99", "gap999"]]).round(1).to_string())
        print("choice of transforms.choose:", d[d.arm == "raw"].groupby(
            ["design", "sd_shift_target"], sort=False).choice.agg(
                lambda c: c.value_counts().to_dict()).to_dict())
    trees = {c: data[c] for c in TREES if c in data}
    print("\n=== verdicts, xi 0.7, clean ===")
    for m in TUNED:
        for design in JUDGED if m in trees else ():
            against("L5", wide(trees[m], "99")[(design, "raw")], const[design]["99"],
                    f"{m} raw on {design} at 0.99 against the constant")
    for c in FOUNDATION:
        if c in data and set(TUNED) <= set(trees):
            print(f"\n{c}")
            if c == "TabPFN-V3 x8":
                rules_tabpfn(data[c], data["TabICLv2 x8"], trees, const)
            else:
                rules(data[c], trees, const)
    if "two_step" in sys.argv[1:]:
        print("\ntree on the median plus the quantile of its residuals, median gap")
        for k in JUDGED:
            g = reference(k, two_step=True)
            print(f"  {k}", {t: f"{g[t].median():.1%}" for t in LEVELS}, "; TabICLv2 x1 raw below in",
                  {t: int((wide(data["TabICLv2 x1"], t)[(k, "raw")] < g[t]).sum())
                   for t in LEVELS} if "TabICLv2 x1" in data else {})


if __name__ == "__main__":
    main()
