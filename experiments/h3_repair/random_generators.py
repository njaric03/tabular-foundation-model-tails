# -*- coding: utf-8 -*-
"""One added row, the cap and the log on generators drawn at random.

Every synthetic result on the added row and on its repair comes from a few designs written
by hand. Here each seed draws its own generator (`designs.RandomGenerator`): the tail family,
the number and kind of features, and the functions that set the scale and the shape. The
arms are raw, clip_200 and log, on the context as drawn and with one row added at the centre
of x, sized to an sd shift. The loss is the expected pinball under the true law, and gap* is
its excess over the loss of the true quantiles.

`fit_shift` is the sd shift of the target the model was given, so of log(y) under the log and
of the capped target under the cap.

Predictions R1 to R5 of 25.12.2026 in PREREGISTRATION.md, verdicts from
`analysis/general_designs.py`.

    MODELS=GBM SEEDS=2 N_TRAIN=400 python -u experiments/h3_repair/random_generators.py
"""
import numpy as np
import pandas as pd

from common import (
    designs,
    env,
    leverage,
    metrics,
    models,
    paths,
    quiet,
    runner,
    tables,
    transforms,
)

quiet.silence()

MODELS = env.models("TabICLv2")
SD_SHIFTS = env.floats("SD_SHIFTS", [1, 20, 50])
SEEDS = env.seeds(env.integer("SEEDS", 60))
N_TRAIN = env.integer("N_TRAIN", 2000)
N_TEST = env.integer("N_TEST", 900)
N_EST = env.integer("N_EST", 1)
OUTPUT = env.text("OUTPUT", "random_generators.csv")
LEVELS = [0.5, 0.9, 0.99, 0.999]
TAGS = ["50", "90", "99", "999"]
ARMS = ["raw", "clip", "log"]
CAP_C = 200.0

COLUMNS = (["model", "sd_shift_target", "arm", "seed", "n_est", "n_train", "n_test",
            "y_transforms", "family", "d", "sd_shift", "fit_shift"]
           + [f"epb{t}" for t in TAGS] + [f"gap{t}" for t in TAGS] + ["seconds", "reason"])
KEY = ["model", "sd_shift_target", "arm", "seed", "n_est", "n_train", "n_test",
       "y_transforms"]


# The last raw fit. A cap that touches nothing leaves the same target and the same fit.
_raw: dict = {}


def measure(cell):
    seed = cell["seed"]
    g = designs.RandomGenerator(seed)
    train = g.draw(cell["n_train"], np.random.default_rng(seed))
    test = g.draw(cell["n_test"], np.random.default_rng(seed + 1_000_000))
    X, y = train.X, train.y
    if cell["sd_shift_target"] > 1.0:
        y0 = metrics.y0_for_sd_shift(y, cell["sd_shift_target"])
        if not np.isfinite(y0):
            raise RuntimeError(f"sd shift {cell['sd_shift_target']} unreachable on this seed")
        X, y = leverage.add_row(X, y, y0)
    y_fit, back, _ = transforms.transform(cell["arm"], CAP_C, y)
    k = tuple(cell[c] for c in KEY if c != "arm")
    if cell["arm"] == "clip" and k in _raw and np.array_equal(y_fit, y):
        q = _raw[k]
    else:
        q = back(models.quantiles(cell["model"], X, y_fit, test.X, seed=seed, levels=LEVELS,
                                  n_est=cell["n_est"]))
    if cell["arm"] == "raw":
        _raw.clear()
        _raw[k] = q
    r = dict(family=g.family, d=g.d, sd_shift=float(metrics.sd_shift(y)),
             fit_shift=float(metrics.sd_shift(y_fit)))
    loss = designs.ExpectedPinball(test)
    for i, (a, t) in enumerate(zip(LEVELS, TAGS)):
        e = float(loss(q[:, i], a).mean())
        r[f"epb{t}"] = e
        r[f"gap{t}"] = e / float(loss(designs.quantile(test, a), a).mean()) - 1
    return r


def main():
    cells = runner.grid(model=MODELS, seed=SEEDS, sd_shift_target=SD_SHIFTS, arm=ARMS,
                        n_est=[N_EST], n_train=[N_TRAIN], n_test=[N_TEST],
                        y_transforms=[models.TABPFN_Y])
    seconds = runner.run(OUTPUT, COLUMNS, KEY, cells, measure,
                         show=lambda r: f"gap99 {r['gap99']:.2%}  gap999 {r['gap999']:.2%}")
    d = tables.ok_rows(pd.read_csv(paths.result(OUTPUT)))
    for t in ("99", "999"):
        print(f"\n=== gap to the true quantiles at 0.{t}, %, median over generators ===")
        print((100 * d.pivot_table(index=["model", "sd_shift_target"], columns="arm",
                                   values=f"gap{t}", aggfunc="median")).round(1).to_string())
    print(f"\ntotal {seconds:.0f}s -> {OUTPUT}")


if __name__ == "__main__":
    main()
