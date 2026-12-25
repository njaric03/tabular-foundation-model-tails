# -*- coding: utf-8 -*-
"""Choosing among raw, the cap and the log by cross-validation inside the context.

`transforms.choose` picks the arm from the context target alone and knows nothing of the
model. Here the context itself is split into FOLDS folds; every arm is fitted on the other
folds, its quantiles at 0.95 and 0.99 are scored on the held-out rows in the units of the
target, and the arm with the lowest loss is taken. No row outside the context is used. The
transform is computed on the fitting folds alone, so a held-out value never sets its own
cap. An extreme row stays in the held-out loss: nobody tells the method which row is wrong.

The contexts are those of `unit_error_confirm.py`, drawn by its own function, so the loss
of the chosen arm on the test rows is in its stored files and this script fits the folds
only. When the cap touches no value of a fold's fitting rows its fit would repeat raw's, and
raw's is reused.

Predictions of 25.12.2026 in PREREGISTRATION.md, verdicts from
`analysis/arm_validation.py`.

    DATASETS=bank8FM MODELS=GBM REPEATS=1 python -u experiments/h3_repair/arm_validation.py
"""
import numpy as np

from common import env, metrics, models, quiet, runner, transforms, tuned
from experiments.h3_repair import unit_error_confirm as run
from experiments.h3_repair.log_guard import context

quiet.silence()

DATASETS = env.names("DATASETS", "bank8FM")
MODELS = env.models("TabICLv2")
REPEATS = env.integer("REPEATS", 10)
N_EST = env.integer("N_EST", 1)
FOLDS = env.integer("FOLDS", 3)
OUTPUT = env.text("OUTPUT", "arm_validation.csv")
ARMS = ["raw", "clip", "log"]
LEVELS, TAGS = [0.95, 0.99], ["95", "99"]
CAP_C = 200.0

COLUMNS = (["dataset", "model", "repeat", "context", "folds", "n_est", "n_fit", "draw_seed"]
           + [f"cv{t}_{a}" for t in TAGS for a in ARMS] + [f"choice{t}" for t in TAGS]
           + ["n_fits", "seconds", "reason"])
KEY = ["dataset", "model", "repeat", "context", "folds", "n_est", "n_fit", "draw_seed"]


def pick(loss):
    """The arm with the lowest loss; on a tie the first of raw, clip, log."""
    return min(ARMS, key=lambda a: (loss[a], ARMS.index(a)))


def measure(cell):
    tuned.use(dataset=cell["dataset"])
    c = context(cell["dataset"], cell["repeat"], cell["context"])
    if c is None:
        return dict(reason="no visible row")
    X, y, *_ = c
    seed = 7000 + cell["repeat"]
    fold = np.random.default_rng([seed, 3]).permutation(len(y)) % cell["folds"]
    q, fits = {a: np.empty((len(y), len(LEVELS))) for a in ARMS}, 0
    for k in range(cell["folds"]):
        fit, held = fold != k, fold == k
        for a in ARMS:
            y_fit, back, n = transforms.transform(a, CAP_C, y[fit])
            if a == "clip" and n == 0:
                q[a][held] = q["raw"][held]
                continue
            q[a][held] = back(models.quantiles(cell["model"], X[fit], y_fit, X[held],
                                               seed=seed, levels=LEVELS, n_est=cell["n_est"]))
            fits += 1
    r = dict(n_fits=fits)
    for i, (a, t) in enumerate(zip(LEVELS, TAGS)):
        loss = {arm: metrics.pinball(y, q[arm][:, i], a) for arm in ARMS}
        r.update({f"cv{t}_{arm}": v for arm, v in loss.items()})
        r[f"choice{t}"] = pick(loss)
    return r


def main():
    cells = [dict(dataset=d, model=m, repeat=r, context=cx, folds=FOLDS, n_est=N_EST,
                  n_fit=run.N_FIT, draw_seed=run.DRAW_SEED)
             for d in DATASETS for m in MODELS for r in range(REPEATS) for cx in run.CONTEXTS]
    seconds = runner.run(OUTPUT, COLUMNS, KEY, cells, measure,
                         show=lambda r: f"0.95 {r['choice95']}  0.99 {r['choice99']}")
    print(f"\ntotal {seconds:.0f}s -> {OUTPUT}")


if __name__ == "__main__":
    main()
