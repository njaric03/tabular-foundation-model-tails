# -*- coding: utf-8 -*-
"""The response to several added rows as their values grow without bound.

A prediction G that scales with the targets, G(c y) = c G(y) for c > 0, and moves with
them, G(y + b) = G(y) + b, obeys for clean targets y with mean ybar and k added rows
with the targets ybar + t v, v fixed,

    G(y, ybar + t v) = ybar + t G((y - ybar) / t, v) = ybar + t D + C + O(1/t)

whenever G is twice differentiable at (0, ..., 0, v). D is the model's own prediction on
the targets (0, ..., 0, v) and C the derivative of G there along (y - ybar, 0). Neither
fit sees t. The script measures D with one fit, C with two, and compares them with the
response at each dose:

    gap_*     largest gap over the test rows between the prediction on (0, ..., 0, S v) / S
              and D, in units of sum |v| / N
    fit_*     slope through the origin, over the test rows, of (q - q_ref) / (t - t_ref)
              on D, against the fit at REF_DOSE, and corr_* their correlation
    err_*     median over the test rows of |q - ybar - t D - C| over
              (median |q - ybar| + sd); err0_* the same without C
    d_*, c_*  medians of D and of C / sd, q_* of the prediction, clean_* without the rows

The dose is sd(all targets) / sd(clean targets). The added rows sit at features drawn
like the context, from a generator seeded by (seed, k). PATTERNS: `equal` v = 1,
`graded` v_j = j / k, `signs` v_j = (-1)^j.

    XI=0.7 SEEDS=3 ROWS=2,5 python -u experiments/h2_leverage/large_extreme_rows.py
"""
import numpy as np
import pandas as pd

from common import env, generator, models, paths, quiet, runner, tables

quiet.silence()

LEVELS = [0.5, 0.9, 0.99, 0.999]
TAGS = ["q50", "q90", "q99", "q999"]
STATS = ["clean", "d", "c", "gap", "q", "fit", "corr", "err", "err0"]
SCALE = 1e6
REF_DOSE = 5000.0
N_TEST = 900
XI = env.floats("XI", [0.3, 0.7, 0.9])
DOSES = env.floats("DOSES", [20000])
ROWS = [int(k) for k in env.floats("ROWS", [2, 5, 20])]
PATTERNS = env.text("PATTERNS", "equal,graded,signs").split(",")
SEEDS = env.seeds(env.integer("SEEDS", 10))
MODELS = env.models("TabICLv2")
N_EST = env.integer("N_EST", 1)
N_TRAIN = env.integer("N_TRAIN", 2000)
OUTPUT = env.text("OUTPUT", "large_extreme_rows.csv")

COLUMNS = (["xi", "model", "rows", "pattern", "dose", "ref_dose", "seed", "n_train", "n_est",
            "t", "t_ref", "ybar", "sd"]
           + [f"{s}_{t}" for s in STATS for t in TAGS] + ["seconds", "reason"])
KEY = ["xi", "model", "rows", "pattern", "dose", "ref_dose", "seed", "n_train", "n_est"]

# The fits every dose of one (xi, model, seed, rows, pattern) shares.
_shared: dict = {}


def direction(pattern, k):
    """The fixed relative sizes v of the k added targets."""
    j = np.arange(1, k + 1)
    return {"equal": np.ones(k), "graded": j / k, "signs": (-1.0) ** j}[pattern]


def size_for_dose(y, v, dose):
    """t for which sd(y, ybar + t v) / sd(y) equals `dose`."""
    n, big = len(y), len(y) + len(v)
    return float(np.std(y) * np.sqrt((dose ** 2 * big - n) / (v @ v - v.sum() ** 2 / big)))


def measure(cell):
    xi, name, seed, k = cell["xi"], cell["model"], cell["seed"], cell["rows"]
    rng = np.random.default_rng(seed)
    train = generator.gpd(cell["n_train"], rng, xi=xi, clip=True)
    test = generator.gpd(N_TEST, rng, xi=xi, clip=True)
    v = direction(cell["pattern"], k)
    added = np.random.default_rng([seed, k]).normal(size=(k, train.X.shape[1]))
    X = np.vstack([train.X, added])
    ybar, sd = float(train.y.mean()), float(train.y.std())
    h = train.y - ybar
    t, t_ref = (size_for_dose(train.y, v, d) for d in (cell["dose"], cell["ref_dose"]))

    def predict(clean, top):
        return models.quantiles(name, X, np.concatenate([clean, top]), test.X, seed=seed,
                                levels=LEVELS, n_est=cell["n_est"])

    key = (xi, name, seed, k, cell["pattern"])
    if key not in _shared:
        _shared.clear()
        zeros = np.zeros(len(h))
        _shared[key] = dict(
            clean=models.quantiles(name, train.X, train.y, test.X, seed=seed, levels=LEVELS,
                                   n_est=cell["n_est"]),
            unit=predict(zeros, v), scaled=predict(zeros, SCALE * v) / SCALE,
            tangent=(predict(h / t_ref, v) - predict(-h / t_ref, v)) * t_ref / 2,
            ref=predict(train.y, ybar + t_ref * v))
    s = _shared[key]
    unit, tangent = s["unit"], s["tangent"]
    is_ref = cell["dose"] == cell["ref_dose"]
    q = s["ref"] if is_ref else predict(train.y, ybar + t * v)

    r = dict(t=t, t_ref=t_ref, ybar=ybar, sd=sd)
    for j, tag in enumerate(TAGS):
        size = np.median(np.abs(q[:, j] - ybar)) + sd
        r[f"clean_{tag}"] = float(np.median(s["clean"][:, j]))
        r[f"d_{tag}"] = float(np.median(unit[:, j]))
        r[f"c_{tag}"] = float(np.median(tangent[:, j]) / sd)
        r[f"gap_{tag}"] = float(np.max(np.abs(s["scaled"][:, j] - unit[:, j]))
                                * len(X) / np.abs(v).sum())
        r[f"q_{tag}"] = float(np.median(q[:, j]))
        r[f"err_{tag}"] = float(np.median(np.abs(q[:, j] - ybar - t * unit[:, j]
                                                 - tangent[:, j])) / size)
        r[f"err0_{tag}"] = float(np.median(np.abs(q[:, j] - ybar - t * unit[:, j])) / size)
        if not is_ref:
            slope = (q[:, j] - s["ref"][:, j]) / (t - t_ref)
            r[f"fit_{tag}"] = float(slope @ unit[:, j] / (unit[:, j] @ unit[:, j]))
            r[f"corr_{tag}"] = float(np.corrcoef(slope, unit[:, j])[0, 1])
    return r


def main():
    cells = runner.grid(xi=XI, model=MODELS, seed=SEEDS, rows=ROWS, pattern=PATTERNS,
                        dose=DOSES, ref_dose=[REF_DOSE], n_train=[N_TRAIN], n_est=[N_EST])
    seconds = runner.run(OUTPUT, COLUMNS, KEY, cells, measure,
                         show=lambda r: f"D99 {r['d_q99']:.2e} | fit "
                                        f"{r.get('fit_q99', float('nan')):.3f} | err "
                                        f"{r['err_q99']:.3f} (without C {r['err0_q99']:.3f})")
    d = tables.ok_rows(pd.read_csv(paths.result(OUTPUT)))
    for col in ("d_q99", "fit_q99", "err_q99", "err_q999"):
        print(f"\n=== {col}, median over seeds ===")
        print(d.pivot_table(index=["rows", "pattern"], columns=["model", "xi"], values=col,
                            aggfunc="median").round(4).to_string())
    print(f"\ntotal {seconds:.0f}s -> {OUTPUT}")


if __name__ == "__main__":
    main()
