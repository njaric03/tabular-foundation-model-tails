# -*- coding: utf-8 -*-
"""How much of the change in tail shape is followed, by context size, with no family assumed?

`sample_complexity.py` measures the share of the shape on one family through the tail index
of a GPD, `tail_families.py` on four power laws at 2000 rows. This script crosses the
context size with five families of three tail classes (DESIGNS=fixed) and with generators
drawn at random (DESIGNS=random), and scores both by `designs.shares`, which compares
log(Q(0.99) / Q(0.9)) with its true value and assumes no family.

MODELS=informed is not a model. It is a maximum likelihood fit that is told the family, that
the log scale is linear in x and the link of the shape, and has to find the weights. It says
how much of the shape the context gives away, on the fixed designs only.

Predictions G1 to G5 of 25.12.2026 in PREREGISTRATION.md, verdicts from
`analysis/general_designs.py`.

    MODELS=GBM N_GRID=500 SEEDS=2 python -u experiments/h1_shape_vs_scale/tail_share.py
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

from common import designs, env, models, paths, quiet, runner, tables

quiet.silence()

INFORMED = "informed"
DESIGNS = env.names("DESIGNS", "fixed,random")
FAMILIES = env.names("FAMILIES", ",".join(designs.FAMILIES))     # of the fixed designs
MODELS = [INFORMED] if env.text("MODELS", "TabICLv2") == INFORMED else env.models("TabICLv2")
N_GRID = env.integers("N_GRID", [500, 2000, 8000])
SEEDS = env.seeds(env.integer("SEEDS", 20))
N_TEST = env.integer("N_TEST", 900)
N_EST = env.integer("N_EST", 1)
OUTPUT = env.text("OUTPUT", "tail_share.csv")
LEVELS = [0.5, 0.9, 0.99]
if set(FAMILIES) - set(designs.FAMILIES):
    raise ValueError(f"unknown family in FAMILIES: {FAMILIES}")
if set(DESIGNS) - {"fixed", "random"}:
    raise ValueError(f"unknown design in DESIGNS: {DESIGNS}")

COLUMNS = ["design", "family", "n_train", "model", "seed", "n_est", "n_test", "y_transforms",
           "d", "shape_share", "scale_share", "shape_true", "scale_true", "n_nonpositive",
           "seconds", "reason"]
KEY = ["design", "family", "n_train", "model", "seed", "n_est", "n_test", "y_transforms"]


def draw(cell):
    """Train and test rows from separate streams, the same test set at every n_train."""
    seed, family = cell["seed"], cell["family"]
    if cell["design"] == "random":
        make = designs.RandomGenerator(seed).draw
    else:
        def make(n, rng):
            return designs.fixed(family, n, rng)
    return (make(cell["n_train"], np.random.default_rng(seed)),
            make(cell["n_test"], np.random.default_rng(seed + 1_000_000)))


def informed(train, test):
    """Quantiles of the maximum likelihood fit that knows the family and both links."""
    lo, hi = designs.SHAPE_RANGE[train.family]
    A, k = np.c_[np.ones(len(train.X)), train.X], train.X.shape[1] + 1
    log_y = np.log(train.y)

    def nll(p):
        log_s = A @ p[:k]
        h = lo + (hi - lo) * norm.cdf(A @ p[k:])
        with np.errstate(over="ignore", invalid="ignore"):
            v = -np.mean(designs.log_density(train.family, np.exp(log_y - log_s), h) - log_s)
        return v if np.isfinite(v) else 1e10

    # Three starts: a constant shape at either end of the range is a flat spot of the
    # likelihood, and one start sometimes ends there.
    fits = []
    for c in (-0.7, 0.0, 0.7):
        start = np.zeros(2 * k)
        start[:k] = np.linalg.lstsq(A, log_y, rcond=None)[0]
        start[k] = c
        fits.append(minimize(nll, start, method="L-BFGS-B", bounds=[(-5, 5)] * (2 * k)))
    p = min(fits, key=lambda r: r.fun).x
    B = np.c_[np.ones(len(test.X)), test.X]
    h = lo + (hi - lo) * norm.cdf(B @ p[k:])
    return np.stack([np.exp(B @ p[:k]) * designs.core(train.family, a, h) for a in LEVELS], 1)


def measure(cell):
    train, test = draw(cell)
    if cell["model"] == INFORMED:
        q = informed(train, test)
    else:
        q = models.quantiles(cell["model"], train.X, train.y, test.X, seed=cell["seed"],
                             levels=LEVELS, n_est=cell["n_est"])
    return dict(d=train.X.shape[1], **designs.shares(*q.T, test))


def main():
    cells = [dict(design=d, family=f, n_train=n, model=m, seed=s, n_est=N_EST, n_test=N_TEST,
                  y_transforms=models.TABPFN_Y)
             for m in MODELS for d in DESIGNS for n in N_GRID for s in SEEDS
             for f in (FAMILIES if d == "fixed" else [designs.RandomGenerator(s).family])]
    seconds = runner.run(OUTPUT, COLUMNS, KEY, cells, measure,
                         show=lambda r: f"shape {r['shape_share']:6.0%}  "
                                        f"scale {r['scale_share']:6.0%}")
    d = tables.ok_rows(pd.read_csv(paths.result(OUTPUT)))
    for col in ("shape_share", "scale_share"):
        print(f"\n=== {col}, median over seeds ===")
        print(d.pivot_table(index=["design", "model", "n_train"],
                            columns=d.family.where(d.design == "fixed", "all"),
                            values=col, aggfunc="median").round(2).to_string())
    print(f"\ntotal {seconds:.0f}s -> {OUTPUT}")


if __name__ == "__main__":
    main()
