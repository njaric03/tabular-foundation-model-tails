# -*- coding: utf-8 -*-
"""The log with an upper bound on its quantiles, on real tables.

The arm log fits on log(y) and comes back through exp, so a small error on the log scale
at 0.999 can return a value far beyond the context: over the stored runs its loss at 0.999
exceeds ten times raw's in a few contexts of a hundred. A bound computed from the context
target alone (`transforms.log_bound`) cuts those values. The contexts are those of
`unit_error_confirm.py`, drawn by its own function from its own seeds, so the losses of
raw, clip_200 and log are in its stored files and only the log is fitted again; every
bound is applied to the same fit.

Protocol, predictions and the choice of the one bound that was tested are in
PREREGISTRATION.md, 25.12.2026; verdicts from `analysis/log_guard.py`.

    DATASETS=bank8FM MODELS=GBM REPEATS=2 python -u experiments/h3_repair/log_guard.py
"""
import numpy as np

from common import datasets, env, metrics, models, quiet, runner, transforms, tuned
from experiments.h3_repair import unit_error_confirm as run

quiet.silence()

DATASETS = env.names("DATASETS", "bank8FM")
MODELS = env.models("TabICLv2")
REPEATS = env.integer("REPEATS", 10)
N_EST = env.integer("N_EST", 1)
OUTPUT = env.text("OUTPUT", "log_guard.csv")
ARMS = ["log"] + [f"log_{b}" for b in transforms.LOG_BOUNDS]

COLUMNS = (["dataset", "model", "repeat", "context", "arm", "n_est", "n_fit", "n_test",
            "draw_seed", "row", "bound"] + [f"n_bounded{t}" for t in run.TAGS]
           + [f"pb{t}" for t in run.TAGS] + ["q999_max", "seconds", "reason"])
KEY = ["dataset", "model", "repeat", "context", "arm", "n_est", "n_fit", "n_test",
       "draw_seed"]

_last: dict = {}


def context(name, repeat, which):
    """X, y of the context with its error, the test rows and the corrupted row or None."""
    X, y = datasets.load(name, positive_only=True)
    if _last.get("name") != name:
        _last.clear()
        _last.update(name=name, draws=run.draws(y))
    idx, visible, random, _ = _last["draws"][repeat]
    fit, test = idx[:run.N_FIT], idx[run.N_FIT:]
    yc, row = y[fit].copy(), {"clean": -1, "visible": visible, "random": random}[which]
    if which != "clean" and row < 0:
        return None
    if row >= 0:
        yc[row] *= run.FACTOR
    return X[fit], yc, X[test], y[test], row


def measure(cell):
    name, arm = cell["dataset"], cell["arm"]
    tuned.use(dataset=name)
    c = context(name, cell["repeat"], cell["context"])
    if c is None:
        return dict(reason="no visible row")
    X, y, Xte, yte, row = c
    k = tuple(cell[c] for c in KEY if c != "arm")
    if _last.get("fit") != k:
        y_fit, back, _ = transforms.transform("log", 0.0, y)
        _last.update(fit=k, q=back(models.quantiles(
            cell["model"], X, y_fit, Xte, seed=7000 + cell["repeat"], levels=run.LEVELS,
            n_est=cell["n_est"])))
    q, r = _last["q"], dict(row=row)
    if arm != "log":
        r["bound"] = transforms.log_bound(arm[len("log_"):], y)
        for i, t in enumerate(run.TAGS):
            r[f"n_bounded{t}"] = int((q[:, i] > r["bound"]).sum())
        q = np.minimum(q, r["bound"])
    for i, (a, t) in enumerate(zip(run.LEVELS, run.TAGS)):
        r[f"pb{t}"] = metrics.pinball(yte, q[:, i], a)
    r["q999_max"] = float(q[:, 3].max())
    return r


def main():
    cells = [dict(dataset=d, model=m, repeat=r, context=cx, arm=a, n_est=N_EST,
                  n_fit=run.N_FIT, n_test=run.N_TEST, draw_seed=run.DRAW_SEED)
             for d in DATASETS for m in MODELS for r in range(REPEATS) for cx in run.CONTEXTS
             for a in ARMS]
    seconds = runner.run(OUTPUT, COLUMNS, KEY, cells, measure,
                         show=lambda r: f"pb99 {r['pb99']:.5g}  pb999 {r['pb999']:.5g}")
    print(f"\ntotal {seconds:.0f}s -> {OUTPUT}")


if __name__ == "__main__":
    main()
