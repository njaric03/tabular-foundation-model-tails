# -*- coding: utf-8 -*-
"""Tree controls with tuned hyperparameters: GBM, XGB, CB and LGBM under one protocol.

    tuned.use(xi=0.7, n_train=2000)                      # which setting's parameters
    tuned.use(dataset="diamonds")                        # or of a real table
    Q = models.quantiles("GBM-tuned", Xtr, ytr, Xte, seed=7000, levels=[0.5, 0.9, 0.99])

Each model is tuned once per setting of the synthetic generator, a pair (xi, context
size), on one clean context that no measurement uses, and is then frozen for every seed,
dose, position, arm and quantile level of that setting. Tuning again on a changed context
would mix the effect of the change with the effect of the tuning.

The search: N_TRIALS random combinations, the same ones for every model and setting,
scored by the pinball loss at 0.99 over the out-of-fold predictions of a 3-fold
cross-validation. XGB and CB stop early on the validation fold, and the frozen number of
trees is the mean over the folds. The segment experiments use the parameters of their
(xi, context size), tuned without the segment feature.

A real table is tuned once, on DATASET_ROWS of its rows drawn at TUNING_SEED, nothing
added or changed, and the parameters are frozen for every subsample, context size and arm.
No measurement uses that draw, but its rows can recur in their test sets, most often in the
small tables: the tuning reads them only through the choice among the combinations.

`experiments/trees/tune_trees.py` runs the search and writes PARAMS, or REAL_PARAMS for
the real tables; without a row for the current setting a tuned model raises. The fixed
configurations stay in `models.quantiles`.
"""
from __future__ import annotations

import functools
import os

import numpy as np
import pandas as pd

from common import generator, metrics, paths

SUFFIX = "-tuned"
BASES = ("GBM", "XGB", "CB", "LGBM")
NAMES = [b + SUFFIX for b in BASES]

# (xi, context size): every setting of the synthetic measurements that hold a GBM row,
# and of the dose curve.
SETTINGS = [(generator.XI_OF_X, 2000), (0.3, 2000), (0.7, 2000), (0.9, 2000), (0.7, 10000),
            # Designs that move the location, at LOCATION_XI (log_scale.py, 25.12.2026).
            ("shift200", 2000), ("shift1000", 2000)]
LOCATION_XI = 0.7

# Every real table with rows of the fixed GBM quantiles. BlogFeedback and MEPS, the widest
# external tables, are in `unit_error_real.py` only and come last.
DATASETS = ["freMTPL2sev", "diamonds", "CPS1988", "218_house_8L", "houses", "house_16H",
            "particulate-matter-ukair-2017", "beMTPL97", "ausprivauto0405", "norauto",
            "AutoClaims", "Brazilian_houses", "Job_Profitability", "stock_fardamento02",
            "nyc-taxi-green-dec-2016", "Airlines_DepDelay_10M", "OnlineNewsPopularity",
            "superconduct", "Buzzinsocialmedia_Twitter", "Allstate_Claims_Severity",
            "MEPS_2016_TOTEXP", "BlogFeedback"]
# The context size of most real-data measurements; the others fit 3000 rows.
DATASET_ROWS = 2000

# The context the parameters are tuned on. The measurements start at 7000.
TUNING_SEED = 6000
N_TRIALS = 30
N_FOLDS = 3
LEVEL = 0.99
# Levels of the cross-validated fit of CB, whose trees serve every level at once.
CB_LEVELS = (0.5, 0.9, 0.99, 0.999)
PATIENCE = 50

PARAMS = "hiperparametri.csv"
REAL_PARAMS = "hiperparametri_stvarni.csv"
PARAM_COLUMNS = ["n_estimators", "max_depth", "learning_rate", "min_samples_leaf",
                 "subsample"]

_setting: tuple | None = None


def base(name: str) -> str:
    return name.removesuffix(SUFFIX)


def _label(xi) -> str:
    return xi if isinstance(xi, str) else f"{float(xi):g}"


def use(*, xi=None, n_train: int | None = None, dataset: str | None = None) -> None:
    """Select the setting whose frozen parameters the tuned models take: `xi` and `n_train`
    of the generator, or a real `dataset`."""
    global _setting
    if (dataset is None) == (xi is None) or (xi is None) != (n_train is None):
        raise ValueError("tuned.use takes xi and n_train, or dataset")
    _setting = (dataset,) if dataset is not None else (_label(xi), int(n_train))


@functools.cache
def _table(real: bool = False) -> dict:
    path = paths.result(REAL_PARAMS if real else PARAMS)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run experiments/trees/tune_trees.py")
    d = pd.read_csv(path, dtype={"xi": str})
    out = {}
    for r in d.to_dict("records"):
        k = (r["model"], r["dataset"]) if real else (r["model"], r["xi"], int(r["n_train"]))
        if k in out:
            raise ValueError(f"{path.name} holds two rows for {k}")
        out[k] = {c: r[c] for c in PARAM_COLUMNS}
    return out


def frozen(name: str) -> dict:
    """The parameters of `name` at the setting last given to `use`."""
    if _setting is None:
        raise RuntimeError(f"{name} needs tuned.use(...) before a fit")
    k, table = (name, *_setting), _table(real=len(_setting) == 1)
    if k not in table:
        raise KeyError(f"no tuned parameters for {k}")
    return table[k]


def combinations() -> list[dict]:
    """The N_TRIALS random combinations. Tree counts, step sizes and leaf sizes are drawn
    evenly on a log scale."""
    rng = np.random.default_rng(TUNING_SEED)

    def log_uniform(lo, hi):
        return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))

    return [dict(n_estimators=round(log_uniform(100, 1000)),
                 max_depth=int(rng.integers(2, 9)),
                 learning_rate=round(log_uniform(0.01, 0.3), 4),
                 min_samples_leaf=round(log_uniform(1, 100)),
                 subsample=round(float(rng.uniform(0.6, 1.0)), 3))
            for _ in range(N_TRIALS)]


def _gbm(p, a, seed):
    from sklearn.ensemble import GradientBoostingRegressor
    return GradientBoostingRegressor(
        loss="quantile", alpha=a, n_estimators=int(p["n_estimators"]),
        max_depth=int(p["max_depth"]), learning_rate=p["learning_rate"],
        min_samples_leaf=int(p["min_samples_leaf"]), subsample=p["subsample"],
        random_state=seed)


def _lgbm(p, a, seed):
    from lightgbm import LGBMRegressor
    depth = int(p["max_depth"])
    # Without the leaf count LightGBM stops at 31 leaves, short of a tree of depth 5.
    return LGBMRegressor(
        objective="quantile", alpha=a, n_estimators=int(p["n_estimators"]),
        max_depth=depth, num_leaves=2 ** depth, learning_rate=p["learning_rate"],
        min_child_samples=int(p["min_samples_leaf"]), subsample=p["subsample"],
        subsample_freq=1, random_state=seed, verbosity=-1,
        # As the fixed LGBM: threads from OMP_NUM_THREADS, a repeatable histogram layout.
        n_jobs=0, deterministic=True, force_col_wise=True)


def _xgb(p, levels, seed, **kw):
    import xgboost as xgb
    # The quantile objective has a hessian of one per row, so min_child_weight counts rows.
    return xgb.XGBRegressor(
        objective="reg:quantileerror", quantile_alpha=np.array(levels),
        n_estimators=int(p["n_estimators"]), max_depth=int(p["max_depth"]),
        learning_rate=p["learning_rate"], min_child_weight=int(p["min_samples_leaf"]),
        subsample=p["subsample"], random_state=seed, verbosity=0, **kw)


def _cb(p, levels, seed):
    from catboost import CatBoostRegressor
    # CatBoost's symmetric trees take no minimum leaf size, so that parameter is unused.
    # It ignores OMP_NUM_THREADS, so the thread count is passed on.
    return CatBoostRegressor(
        loss_function="MultiQuantile:alpha=" + ",".join(str(a) for a in levels),
        iterations=int(p["n_estimators"]), depth=int(p["max_depth"]),
        learning_rate=p["learning_rate"], bootstrap_type="Bernoulli",
        subsample=p["subsample"], random_seed=seed, verbose=False,
        allow_writing_files=False, thread_count=int(os.environ.get("OMP_NUM_THREADS") or -1))


def quantiles(name: str, Xtr, ytr, Xte, seed: int, levels, params: dict | None = None):
    """(n_test, len(levels)) from tuned model `name`, at the frozen parameters unless
    `params` are given."""
    b, p = base(name), params or frozen(name)
    if b in ("GBM", "LGBM"):
        make = _gbm if b == "GBM" else _lgbm
        return np.column_stack([make(p, a, seed).fit(Xtr, ytr).predict(Xte) for a in levels])
    m = (_xgb if b == "XGB" else _cb)(p, levels, seed)
    m.fit(Xtr, ytr)
    return np.asarray(m.predict(Xte), dtype=float).reshape(len(Xte), -1)


def _stop(losses) -> int:
    """The number of trees early stopping keeps, from the validation loss after each."""
    best = 0
    for i, v in enumerate(losses):
        if v < losses[best]:
            best = i
        elif i - best >= PATIENCE:
            break
    return best + 1


def fold_prediction(b: str, p: dict, Xa, ya, Xb, yb) -> tuple[np.ndarray, int]:
    """Q(LEVEL) for the validation fold and the number of trees behind it."""
    if b in ("GBM", "LGBM"):
        q = quantiles(b, Xa, ya, Xb, TUNING_SEED, [LEVEL], p)
        return q[:, 0], int(p["n_estimators"])
    if b == "XGB":
        m = _xgb(p, [LEVEL], TUNING_SEED, early_stopping_rounds=PATIENCE)
        m.fit(Xa, ya, eval_set=[(Xb, yb)], verbose=False)
        return np.asarray(m.predict(Xb), dtype=float).ravel(), int(m.best_iteration) + 1
    # CatBoost's own stopping rule would average the loss over CB_LEVELS.
    m = _cb(p, CB_LEVELS, TUNING_SEED).fit(Xa, ya)
    i = CB_LEVELS.index(LEVEL)
    staged = [np.asarray(q)[:, i] for q in m.staged_predict(Xb)]
    n = _stop([metrics.pinball(yb, q, LEVEL) for q in staged])
    return staged[n - 1], n


def context(xi, n_train: int):
    """The clean context one setting is tuned on, drawn as its measurements draw theirs."""
    if xi in generator.LOCATION:
        rng = np.random.default_rng(TUNING_SEED)
        c = generator.covariates(n_train, rng, xi=LOCATION_XI)
        U = np.clip(rng.random(n_train), 1e-9, 1 - 1e-9)
        y = generator.location(xi, c.lin) + metrics.gpd_quantile(U, LOCATION_XI)
        return generator.Data(X=c.X, y=y, s=np.ones(n_train), xi=c.xi)
    return generator.gpd(n_train, np.random.default_rng(TUNING_SEED), xi=xi,
                         clip=xi != generator.XI_OF_X)


def real_context(dataset: str) -> tuple[np.ndarray, np.ndarray]:
    """The rows one real table is tuned on, among those with a positive target."""
    from common import datasets
    X, y = datasets.load(dataset, positive_only=True)
    if len(y) < DATASET_ROWS:
        raise RuntimeError(f"too few rows ({len(y)})")
    idx = np.random.default_rng(TUNING_SEED).permutation(len(y))[:DATASET_ROWS]
    return X[idx], y[idx]


def folds(n: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """(fit, validation) row indices of the cross-validation, the same for every trial."""
    parts = np.array_split(np.random.default_rng([TUNING_SEED, 1]).permutation(n), N_FOLDS)
    return [(np.concatenate(parts[:i] + parts[i + 1:]), parts[i]) for i in range(N_FOLDS)]


def score(b: str, p: dict | None, X, y) -> tuple[float, int]:
    """The cross-validated pinball at LEVEL and the mean number of trees on the context
    (X, y). `p` None scores the fixed configuration of `models.quantiles`, for reference."""
    from common import models
    q, trees = np.empty(len(y)), []
    for a, v in folds(len(y)):
        if p is None:
            # CatBoost's MultiQuantile refuses a single level.
            levels = CB_LEVELS if b == "CB" else (LEVEL,)
            q[v] = models.quantiles(b, X[a], y[a], X[v], seed=TUNING_SEED,
                                    levels=levels)[:, levels.index(LEVEL)]
        else:
            q[v], n = fold_prediction(b, p, X[a], y[a], X[v], y[v])
            trees.append(n)
    return metrics.pinball(y, q, LEVEL), round(np.mean(trees)) if trees else 0
