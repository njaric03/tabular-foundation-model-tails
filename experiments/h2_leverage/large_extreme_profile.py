# -*- coding: utf-8 -*-
"""D by the number of added rows: the prediction on the targets (0, ..., 0, 1, ..., 1).

By the large-extreme law the response to k rows that all grow like t is t D in the end,
and D is the model's prediction on a context whose clean targets are 0 and whose k added
targets are 1. A sample quantile of level a has D = 0 while k / N < 1 - a and D = 1
above, so the measured D against that step says how much of the response is owed to
the level and how much is the model's own. No clean target enters; xi and seed fix the
features only.

    d_*   median over the test rows of the prediction on (0, ..., 0, 1, ..., 1)
    lo_*, hi_*   its 5th and 95th percentile over the test rows

    SEEDS=3 ROWS=1,5,50 python -u experiments/h2_leverage/large_extreme_profile.py
"""
import numpy as np
import pandas as pd

from common import env, generator, models, paths, quiet, runner, tables

quiet.silence()

LEVELS = [0.5, 0.9, 0.99, 0.999]
TAGS = ["q50", "q90", "q99", "q999"]
N_TEST = 900
ROWS = [int(k) for k in env.floats("ROWS", [1, 2, 5, 10, 20, 50, 100, 200])]
SEEDS = env.seeds(env.integer("SEEDS", 10))
MODELS = env.models("TabICLv2")
N_EST = env.integer("N_EST", 1)
N_TRAIN = env.integer("N_TRAIN", 2000)
OUTPUT = env.text("OUTPUT", "large_extreme_profile.csv")

COLUMNS = (["model", "rows", "seed", "n_train", "n_est", "share"]
           + [f"{s}_{t}" for s in ("d", "lo", "hi") for t in TAGS] + ["seconds", "reason"])
KEY = ["model", "rows", "seed", "n_train", "n_est"]


def measure(cell):
    seed, k, n = cell["seed"], cell["rows"], cell["n_train"]
    rng = np.random.default_rng(seed)
    train = generator.gpd(n, rng, xi=0.7, clip=True)
    test = generator.gpd(N_TEST, rng, xi=0.7, clip=True)
    added = np.random.default_rng([seed, k]).normal(size=(k, train.X.shape[1]))
    y = np.concatenate([np.zeros(n), np.ones(k)])
    q = models.quantiles(cell["model"], np.vstack([train.X, added]), y, test.X, seed=seed,
                         levels=LEVELS, n_est=cell["n_est"])
    r = dict(share=k / (n + k))
    for j, tag in enumerate(TAGS):
        lo, mid, hi = np.percentile(q[:, j], [5, 50, 95])
        r.update({f"d_{tag}": float(mid), f"lo_{tag}": float(lo), f"hi_{tag}": float(hi)})
    return r


def main():
    cells = runner.grid(model=MODELS, seed=SEEDS, rows=ROWS, n_train=[N_TRAIN], n_est=[N_EST])
    seconds = runner.run(OUTPUT, COLUMNS, KEY, cells, measure,
                         show=lambda r: " ".join(f"{r[f'd_{t}']:.2e}" for t in TAGS))
    d = tables.ok_rows(pd.read_csv(paths.result(OUTPUT)))
    print(d.groupby(["model", "rows"])[[f"d_{t}" for t in TAGS]].median().to_string())
    print(f"\ntotal {seconds:.0f}s -> {OUTPUT}")


if __name__ == "__main__":
    main()
