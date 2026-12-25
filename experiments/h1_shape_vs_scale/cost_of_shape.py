# -*- coding: utf-8 -*-
"""What a model pays for the share of the tail shape it does not follow.

If a forecast has the right Q(0.9) and follows a share phi of the change of
log(Q(a) / Q(0.9)) over x, its excess expected pinball loss is about (1 - phi)^2 times
the excess of a forecast that follows none of it. The script measures phi as
`tail_share.py` does and compares that law with the model's own loss on the true anchor:

    actual_*   excess expected pinball loss of the model's quantile over the true one
    shape_*    the same for true Q(0.9) times the model's own Q(a) / Q(0.9)
    none_*     the same for true Q(0.9) times exp(mean log(Q(a) / Q(0.9))): phi = 0
    law_*      (1 - phi)^2 * none
    exact_*    the same for the forecast that follows exactly the share phi

Excesses are ratios of means over the test rows, under the law of the design, by
`designs.ExpectedPinball`. Predictions Z3 and Z4 of 25.12.2026 in PREREGISTRATION.md,
verdicts from `analysis/cost_of_shape.py`.

    MODELS=GBM N_GRID=500 SEEDS=2 python -u experiments/h1_shape_vs_scale/cost_of_shape.py
"""
import numpy as np
import pandas as pd

from common import designs, env, models, paths, quiet, runner, tables

quiet.silence()

MODELS = env.models("TabICLv2")
N_GRID = env.integers("N_GRID", [2000])
SEEDS = env.seeds(env.integer("SEEDS", 10))
N_TEST = env.integer("N_TEST", 900)
N_EST = env.integer("N_EST", 1)
OUTPUT = env.text("OUTPUT", "cost_of_shape.csv")
LEVELS = [0.5, 0.9, 0.99, 0.999]
TAILS = {"q99": 0.99, "q999": 0.999}
STATS = ["actual", "shape", "none", "law", "exact"]

COLUMNS = (["family", "n_train", "model", "seed", "n_est", "n_test", "y_transforms",
            "shape_share", "scale_share", "n_nonpositive"]
           + [f"{s}_{t}" for s in STATS for t in TAILS] + ["seconds", "reason"])
KEY = ["family", "n_train", "model", "seed", "n_est", "n_test", "y_transforms"]


def costs(q, test, phi):
    """The five excesses at each tail level; `q` holds LEVELS in its columns."""
    loss = designs.ExpectedPinball(test)
    anchor = designs.quantile(test, 0.9)
    out = {}
    for tag, a in TAILS.items():
        true = designs.quantile(test, a)
        best = loss(true, a).mean()
        gap = np.log(true / anchor)
        own = np.where(q[:, 1] > 0, q[:, LEVELS.index(a)] / q[:, 1], np.nan)
        forecasts = dict(actual=q[:, LEVELS.index(a)], shape=anchor * own,
                         none=anchor * np.exp(gap.mean()),
                         exact=anchor * np.exp(gap.mean() + phi * (gap - gap.mean())))
        for name, f in forecasts.items():
            out[f"{name}_{tag}"] = float(loss(f, a).mean() / best - 1)
        out[f"law_{tag}"] = (1 - phi) ** 2 * out[f"none_{tag}"]
    return out


def measure(cell):
    seed, family = cell["seed"], cell["family"]
    train = designs.fixed(family, cell["n_train"], np.random.default_rng(seed))
    test = designs.fixed(family, cell["n_test"], np.random.default_rng(seed + 1_000_000))
    q = models.quantiles(cell["model"], train.X, train.y, test.X, seed=seed, levels=LEVELS,
                         n_est=cell["n_est"])
    s = designs.shares(q[:, 0], q[:, 1], q[:, 2], test)
    return dict(shape_share=s["shape_share"], scale_share=s["scale_share"],
                n_nonpositive=s["n_nonpositive"], **costs(q, test, s["shape_share"]))


def main():
    cells = runner.grid(model=MODELS, n_train=N_GRID, family=designs.FAMILIES, seed=SEEDS,
                        n_est=[N_EST], n_test=[N_TEST], y_transforms=[models.TABPFN_Y])
    seconds = runner.run(OUTPUT, COLUMNS, KEY, cells, measure,
                         show=lambda r: f"share {r['shape_share']:5.0%}  shape "
                                        f"{r['shape_q99']:6.1%}  law {r['law_q99']:6.1%}  "
                                        f"actual {r['actual_q99']:6.1%}")
    d = tables.ok_rows(pd.read_csv(paths.result(OUTPUT)))
    cols = ["shape_share"] + [f"{s}_{t}" for t in TAILS for s in STATS]
    print(d.groupby(["model", "n_train", "family"])[cols].median().round(3).to_string())
    print(f"\ntotal {seconds:.0f}s -> {OUTPUT}")


if __name__ == "__main__":
    main()
