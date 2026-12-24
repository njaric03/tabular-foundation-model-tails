# -*- coding: utf-8 -*-
"""What one extreme row does at the shifts data contain: the compression or the row.

Adding a value with sd shift k to n clean targets does two things to the standardised
context the model sees. The clean targets are compressed, z_i / k - z0 / n, and one row
appears at z0 = sqrt(n (1 - n / ((n + 1) k^2))). The library cannot build one without the
other; `common/adapters/tabicl_z.py` can. Every arm is mapped back by a mean and an sd:

    lib          the library on the context with the row
    both         compressed clean targets and the row, by the adapter; equals lib
    compressed   compressed clean targets without the row, mapped back as `both`
    row          clean standardised targets and the row at z0, mapped back as the clean fit
    clean_scale  clean standardised targets and the row at its value on the clean scale,
                 (y0 - ybar) / sd, mapped back as the clean fit: standardising without it

A model equivariant to the location and scale of the targets would return the clean
prediction in the arm `compressed`, exactly. Per arm and level, `q_*` is the median
predicted quantile and `r_*` the median over the test rows of the relative change against
the clean fit by the adapter. `check` is the largest relative gap over rows and levels
between the adapter and the library, on the clean context and, in the arm `both`, on the
context with the row.

    XI=0.7 SEEDS=3 python -u experiments/h2_leverage/compression.py
"""
import numpy as np
import pandas as pd

from common import env, generator, leverage, metrics, models, paths, quiet, runner, tables
from common.adapters import tabicl_z

quiet.silence()

LEVELS = [0.5, 0.9, 0.99, 0.999]
TAGS = ["q50", "q90", "q99", "q999"]
ARMS = ["lib", "both", "compressed", "row", "clean_scale"]
N_TEST = 900
MODEL = "TabICLv2"
XI = env.floats("XI", [0.3, 0.7, 0.9])
DOSES = env.floats("DOSES", [4, 20, 50])
SEEDS = env.seeds(env.integer("SEEDS", 10))
N_EST = env.integer("N_EST", 1)
N_TRAIN = env.integer("N_TRAIN", 2000)
OUTPUT = env.text("OUTPUT", "compression.csv")

COLUMNS = (["xi", "model", "dose", "arm", "seed", "n_train", "n_est", "sd_shift", "y0",
            "z0", "ybar", "sd", "check"]
           + [f"{s}_{t}" for s in ("clean", "q", "r") for t in TAGS] + ["seconds", "reason"])
KEY = ["xi", "model", "dose", "arm", "seed", "n_train", "n_est"]

# The clean fits of the last (xi, seed): by the adapter and by the library.
_clean: dict = {}


def measure(cell):
    xi, seed, dose, arm = cell["xi"], cell["seed"], cell["dose"], cell["arm"]
    n_est = cell["n_est"]
    rng = np.random.default_rng(seed)
    train = generator.gpd(cell["n_train"], rng, xi=xi, clip=True)
    test = generator.gpd(N_TEST, rng, xi=xi, clip=True)
    n = len(train.y)
    ybar, sd = float(train.y.mean()), float(train.y.std())
    z = (train.y - ybar) / sd

    def model(X, targets):
        return tabicl_z.standardised(X, targets, test.X, seed, LEVELS, n_est,
                                     device=models.TABICL_DEVICE)

    def library(X, y):
        return models.quantiles(MODEL, X, y, test.X, seed=seed, levels=LEVELS, n_est=n_est)

    if (xi, seed) not in _clean:
        _clean.clear()
        _clean[(xi, seed)] = (ybar + sd * model(train.X, z), library(train.X, train.y))
    q_clean, lib_clean = _clean[(xi, seed)]
    check = float(np.max(np.abs(q_clean / lib_clean - 1)))

    y0 = metrics.y0_for_sd_shift(train.y, dose)
    if not np.isfinite(y0):
        return dict(reason=f"sd shift {dose} unreachable")
    X_row, y_row = leverage.add_row(train.X, train.y, y0)
    mean_row, sd_row = float(y_row.mean()), float(y_row.std())
    z_row = (y_row - mean_row) / sd_row
    z0 = float(z_row[-1])

    if arm == "lib":
        q = library(X_row, y_row)
    elif arm == "both":
        q = mean_row + sd_row * model(X_row, z_row)
        check = max(check, float(np.max(np.abs(q / library(X_row, y_row) - 1))))
    elif arm == "compressed":
        q = mean_row + sd_row * model(train.X, z_row[:n])
    elif arm == "row":
        q = ybar + sd * model(X_row, np.append(z, z0))
    elif arm == "clean_scale":
        q = ybar + sd * model(X_row, np.append(z, (y0 - ybar) / sd))
    else:
        raise ValueError(f"arm {arm!r}")

    r = dict(sd_shift=metrics.sd_shift(y_row), y0=float(y0), z0=z0, ybar=ybar, sd=sd,
             check=check)
    for j, t in enumerate(TAGS):
        r[f"clean_{t}"] = float(np.median(q_clean[:, j]))
        r[f"q_{t}"] = float(np.median(q[:, j]))
        r[f"r_{t}"] = float(np.median(q[:, j] / q_clean[:, j] - 1))
    return r


def main():
    cells = runner.grid(xi=XI, model=[MODEL], seed=SEEDS, dose=DOSES, arm=ARMS,
                        n_train=[N_TRAIN], n_est=[N_EST])
    seconds = runner.run(OUTPUT, COLUMNS, KEY, cells, measure,
                         show=lambda r: f"q99 {r['r_q99']:+.1%} q999 {r['r_q999']:+.1%}")
    d = tables.ok_rows(pd.read_csv(paths.result(OUTPUT)))
    for col in ("r_q99", "r_q999"):
        print(f"\n=== {col}, median over seeds ===")
        print(d.pivot_table(index=["xi", "dose"], columns="arm", values=col,
                            aggfunc="median")[ARMS].round(3).to_string())
    print(f"\ntotal {seconds:.0f}s -> {OUTPUT}")


if __name__ == "__main__":
    main()
