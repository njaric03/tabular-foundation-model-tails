# -*- coding: utf-8 -*-
"""Verdicts of predictions L1 to L5 of 25.12.2026: designs whose features move the location
far enough that a constant forecast is wrong.

Reads the outputs of `run/log_location.sh`; written with the predictions, before any of its
runs. A unit is a seed, 20 per design, xi 0.7, clean context. `constant` is the context's
own quantile as the forecast for every row. A file that is not there yet is skipped.

    python -m analysis.log_location
"""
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


def constant(design, n_train=2000, n_test=900):
    """Gap of the context's own quantile, clean context: seeds by level."""
    out = {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)           # the draws of log_scale.sample
        lin = generator.covariates(n_train, rng, xi=XI).lin
        U = np.clip(rng.random(n_train), 1e-9, 1 - 1e-9)
        y = generator.location(design, lin) + metrics.gpd_quantile(U, XI)
        loc = generator.location(design, generator.covariates(n_test, rng, xi=XI).lin)
        for t, a in LEVELS.items():
            e, o = (np.mean(metrics.gpd_expected_pinball(q - loc, 1.0, XI, a)
                            - a * metrics.gpd_cap_offset(1.0, XI))
                    for q in (np.quantile(y, a), loc + metrics.gpd_quantile(a, XI)))
            out[(seed, t)] = e / o - 1
    return pd.Series(out).unstack()


def wide(d, t):
    """Seeds by (design, arm), the gap at level t on the clean context."""
    d = d[d.sd_shift_target == 1]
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


def main():
    pd.set_option("display.width", 220)
    const = {k: constant(k) for k in JUDGED}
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
            rules(data[c], trees, const)


if __name__ == "__main__":
    main()
