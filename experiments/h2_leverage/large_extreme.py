# -*- coding: utf-8 -*-
"""The response to one added row as its value grows without bound.

A model that standardises the context targets, q = m + s * F(z), sees the added value M
only through the standardised context, and that context has a limit as M grows: the clean
rows at -1/sqrt(n), the added row at sqrt(n). A first-order expansion of F there gives

    q(x) = ybar + (M - ybar) * D(x) + sum_i a_i(x) * (y_i - ybar) + O(1/M)

where D(x) is the model's own prediction on the context with the targets (0, ..., 0, 1)
and neither D nor the weights a_i depend on the clean targets. The script measures D with
one extra fit and compares it with the response to the row at each dose:

    gap_*     largest gap over the test rows between the prediction on (0, ..., 0, C) / C
              and D, in units of 1 / (n + 1), the mean of the targets (0, ..., 0, 1);
              equiv_* is the largest relative gap, which is not defined where D
              crosses zero
    slope_*   median over the test rows of (q - q_ref) / (M - M_ref) / D, against the
              fit at REF_DOSE, and corr_* the correlation of that slope with D
    ratio_*   median over the test rows of (ybar + (M - ybar) * D) / q
    q_*       median predicted quantile with the row, clean_* without it
    delta_*   median over the test rows of (q - q_clean) / sd, the change in clean sd
    rest_*    median over the test rows of (q - ybar - (M - ybar) * D) / sd, what the
              response keeps beyond the linear term

The dose is the sd shift, as in `influence.py` with DOSE_MODE=sd; the row sits at the
centre of the features.

    XI=0.7 SEEDS=3 MODELS=TabICLv2 python -u experiments/h2_leverage/large_extreme.py
"""
import numpy as np
import pandas as pd

from common import env, generator, leverage, metrics, models, paths, quiet, runner, tables

quiet.silence()

LEVELS = [0.5, 0.9, 0.99, 0.999]
TAGS = ["q50", "q90", "q99", "q999"]
STATS = ["clean", "d", "equiv", "gap", "q", "ratio", "slope", "corr", "delta", "rest"]
SCALE = 1e6
REF_DOSE = 5000.0
N_TEST = 900
XI = env.floats("XI", [0.3, 0.7, 0.9])
DOSES = env.floats("DOSES", [4, 20, 50, 1000, 5000, 20000])
SEEDS = env.seeds(env.integer("SEEDS", 10))
MODELS = env.models("TabICLv2")
N_EST = env.integer("N_EST", 1)
N_TRAIN = env.integer("N_TRAIN", 2000)
OUTPUT = env.text("OUTPUT", "large_extreme.csv")

COLUMNS = (["xi", "model", "dose", "ref_dose", "seed", "n_train", "n_est", "y_transforms",
            "sd_shift", "y0", "y0_ref", "ybar", "sd"]
           + [f"{s}_{t}" for s in STATS for t in TAGS] + ["seconds", "reason"])
KEY = ["xi", "model", "dose", "ref_dose", "seed", "n_train", "n_est", "y_transforms"]

# The fits every dose of one (xi, model, seed) shares: clean, unit, scaled unit, reference.
_shared: dict = {}


def measure(cell):
    xi, name, seed, dose = cell["xi"], cell["model"], cell["seed"], cell["dose"]
    rng = np.random.default_rng(seed)
    train = generator.gpd(cell["n_train"], rng, xi=xi, clip=True)
    test = generator.gpd(N_TEST, rng, xi=xi, clip=True)
    x0 = np.zeros((1, train.X.shape[1]))

    def predict(y, y0=None):
        X = train.X if y0 is None else leverage.add_row(train.X, y, y0, x0)[0]
        y = y if y0 is None else np.append(y, y0)
        return models.quantiles(name, X, y, test.X, seed=seed, levels=LEVELS,
                                n_est=cell["n_est"])

    y0_ref = metrics.y0_for_sd_shift(train.y, cell["ref_dose"])
    y0 = metrics.y0_for_sd_shift(train.y, dose)
    if not (np.isfinite(y0) and np.isfinite(y0_ref)):
        return dict(reason=f"sd shift {dose} or {cell['ref_dose']} unreachable")

    if (xi, name, seed) not in _shared:
        _shared.clear()
        zeros = np.zeros(len(train.y))
        _shared[(xi, name, seed)] = dict(clean=predict(train.y), unit=predict(zeros, 1.0),
                                         scaled=predict(zeros, SCALE) / SCALE,
                                         ref=predict(train.y, y0_ref))
    s = _shared[(xi, name, seed)]
    unit = s["unit"]
    ybar = float(train.y.mean())
    is_ref = dose == cell["ref_dose"]
    q = s["ref"] if is_ref else predict(train.y, y0)

    r = dict(sd_shift=metrics.sd_shift(np.append(train.y, y0)), y0=float(y0),
             y0_ref=float(y0_ref), ybar=ybar, sd=float(train.y.std()))
    for j, t in enumerate(TAGS):
        r[f"clean_{t}"] = float(np.median(s["clean"][:, j]))
        r[f"d_{t}"] = float(np.median(unit[:, j]))
        r[f"equiv_{t}"] = float(np.max(np.abs(s["scaled"][:, j] / unit[:, j] - 1)))
        r[f"gap_{t}"] = float(np.max(np.abs(s["scaled"][:, j] - unit[:, j])) * (len(train.y) + 1))
        r[f"q_{t}"] = float(np.median(q[:, j]))
        r[f"delta_{t}"] = float(np.median(q[:, j] - s["clean"][:, j]) / train.y.std())
        r[f"rest_{t}"] = float(np.median(q[:, j] - ybar - (y0 - ybar) * unit[:, j])
                               / train.y.std())
        r[f"ratio_{t}"] = float(np.median((ybar + (y0 - ybar) * unit[:, j]) / q[:, j]))
        if not is_ref:
            slope = (q[:, j] - s["ref"][:, j]) / (y0 - y0_ref)
            r[f"slope_{t}"] = float(np.median(slope / unit[:, j]))
            r[f"corr_{t}"] = float(np.corrcoef(slope, unit[:, j])[0, 1])
    return r


def main():
    cells = runner.grid(xi=XI, model=MODELS, seed=SEEDS, dose=DOSES, ref_dose=[REF_DOSE],
                        n_train=[N_TRAIN], n_est=[N_EST], y_transforms=[models.TABPFN_Y])
    seconds = runner.run(OUTPUT, COLUMNS, KEY, cells, measure,
                         show=lambda r: f"q99 {r['q_q99'] / r['clean_q99']:.2f} of clean | "
                                        f"formula/q {r['ratio_q99']:.3f} | slope/D "
                                        f"{r.get('slope_q99', float('nan')):.3f}")
    d = tables.ok_rows(pd.read_csv(paths.result(OUTPUT)))
    for col in ("ratio_q99", "slope_q99", "slope_q999"):
        print(f"\n=== {col}, median over seeds ===")
        print(d.pivot_table(index="dose", columns=["model", "xi"], values=col,
                            aggfunc="median").round(3).to_string())
    print(f"\ntotal {seconds:.0f}s -> {OUTPUT}")


if __name__ == "__main__":
    main()
