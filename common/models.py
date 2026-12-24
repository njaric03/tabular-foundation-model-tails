# -*- coding: utf-8 -*-
"""The one place a model is built and asked for quantiles or a mean.

    Q = models.quantiles("TabPFN-V3", Xtr, ytr, Xte, seed=7000, levels=[0.5, 0.9, 0.99])
    m = models.mean("TabDPT", Xtr, ytr, Xte, seed=7000)

Every model gets `random_state=seed` (rule 4). An unknown name raises instead of
falling through to a default model. The tree controls run at fixed settings on every
dataset while the foundation models run at their defaults; for the robustness claim
that is irrelevant, for the H1 table it is a limitation to state.
"""
from __future__ import annotations

import numpy as np

from common import env, tuned

# Other spellings that older MODELS= invocations used.
SYNONYMS = {
    "TabPFNv3": "TabPFN-V3", "TabPFN-v3": "TabPFN-V3",
    "TabPFNv2": "TabPFN-v2.5", "TabICL": "TabICLv2",
    "GradientBoosting": "GBM", "XGBoost": "XGB", "CatBoost": "CB",
    "LightGBM": "LGBM",
    "TabPFN-3.5": "TabPFN-v3.5", "TabPFN-3.5-Fast": "TabPFN-v3.5-Fast",
    "Kumo": "Kumo-Tabular", "KumoTabular": "Kumo-Tabular",
    "TabLDM": "Xiaomi-TabLDM",
}

# TabPFN generations other than V3, selected through `model_path`; 8.4.0 ships them.
TABPFN_PATHS = {
    "TabPFN-v2.5": "tabpfn-v2.5-regressor-v2.5_real.ckpt",
    "TabPFN-v2.6": "tabpfn-v2.6-regressor-v2.6_default.ckpt",
}
# 9.0.0 adds 3.5 and makes it the default, so under 9.0.0 an unpinned V3 would silently
# be 3.5. V3 is pinned there to the file 8.4.0 loads by default; under 8.4.0 it stays
# unpinned, as every existing V3 row was measured.
TABPFN_PATHS_9 = {
    "TabPFN-V3": "tabpfn-v3-regressor-v3_default.ckpt",
    "TabPFN-v3.5": "tabpfn-v3.5-20260909.safetensors",
    "TabPFN-v3.5-Fast": "tabpfn-v3.5-fast-20260909.safetensors",
}

# Small models pre-trained here, one per arm of prior (A) and target encoding (B) and
# pre-training seed; see common/adapters/nanotabpfn.py. Seeds 1 to 3 are the first
# setting, 1024-row tables; 11 and 12 the second, 256-row tables; 41 and 42 the third,
# 50-row tables at a learning rate of 3e-4, the first setting whose models learn anything;
# 61 to 71 later local attempts; 81 and 82 the runs on a Colab GPU in bf16.
# The seed says which setting a checkpoint and a result row belong to.
NANOTABPFN = [f"nanoTabPFN-A{a}B{b}-s{s}" for a in (0, 1) for b in (0, 1)
              for s in (1, 2, 3, 11, 12, 41, 42, 61, 62, 63, 71, 72, 81, 82, 91, 92, 93)]
# Arm A1B0 split into its two treatments, the heavy tail alone (AT) and the contaminated
# context alone (AC), in the 256-row stage of the curriculum.
NANOTABPFN += [f"nanoTabPFN-A{a}B0-s{s}" for a in ("T", "C") for s in (92, 93)]

# TabICLv2 after continued pre-training on the prior arms of
# experiments/h3_repair/tabicl_prior_finetune.py, read from local checkpoints.
TABICL_FT = [f"TabICLv2-FT-A{a}-s{s}" for a in (0, 1) for s in (1, 2)]
TABICL_FT_DIR = ".cache/tfmp/tabicl_ft"

SUPPORTED = ["GBM", "XGB", "CB", "LGBM", "TabICLv2", "TabPFN-V3", "TabPFN-v2.5",
             "TabPFN-v2.6", "EXAONE", "TabDPT", "TabFM",
             "TabPFN-v3.5", "TabPFN-v3.5-Fast", "Causilo", "LimiX-2",
             # December 2026, TabArena v0.1.9.21: two 999-quantile heads
             "Kumo-Tabular", "TabAbax", "Causilo-1.5",
             # 17.12.2026: on TabArena since September, second on regression Elo
             "Xiaomi-TabLDM",
             # through Prior Labs' API only, its weights are not released
             "TabPFN-4",
             # a decision model with no numeric output, in `exceedance` only
             "Laya"] + NANOTABPFN + TABICL_FT + tuned.NAMES

# Levels on which a quantile head is read back as a distribution function in `exceedance`.
GRID = np.round(np.arange(1, 1000) / 1000, 3)

# CATEGORICAL=native passes the columns `datasets.prepare` coded from categories to
# TabPFN as `categorical_features_indices`; the script sets CATEGORICAL_INDICES from
# `datasets.LAST`. TabICL 2.1.1 has no such parameter.
CATEGORICAL = env.text("CATEGORICAL", "") == "native"
CATEGORICAL_INDICES: list = []

# TABPFN_Y=none fits every TabPFN member on the untransformed target. The default ensemble
# cycles REGRESSION_Y_PREPROCESS_TRANSFORMS = (None, "safepower"), so four of eight members
# fit a power transform of y; a single member gets the first, None. Added 28.10.2026 to
# test why TabICLv2's leverage survives its ensemble; `default` is every earlier row.
TABPFN_Y = env.text("TABPFN_Y", "default")
if TABPFN_Y not in ("default", "none"):
    raise ValueError(f"TABPFN_Y={TABPFN_Y!r}: expected default or none")

# TABPFN_PRECISION=fp32 runs the local TabPFN generations in torch.float32. Unset or `auto`
# leaves the package default, which on a GPU is fp16 autocast and on this CPU float32, so
# every GPU row before 22.12.2026 was measured under autocast.
TABPFN_PRECISION = env.text("TABPFN_PRECISION", "auto")
if TABPFN_PRECISION not in ("auto", "fp32"):
    raise ValueError(f"TABPFN_PRECISION={TABPFN_PRECISION!r}: expected auto or fp32")

# TabICL's device and precision. Unset is the CPU, as every TabICLv2 row before 23.12.2026.
# On a GPU the package turns on fp16 autocast above 1024 rows; `fp32` keeps it off.
TABICL_DEVICE = env.text("TABICL_DEVICE", "cpu")
TABICL_PRECISION = env.text("TABICL_PRECISION", "auto")
if TABICL_PRECISION not in ("auto", "fp32"):
    raise ValueError(f"TABICL_PRECISION={TABICL_PRECISION!r}: expected auto or fp32")


API_MODELS = {"TabPFN-4"}


def local_tabpfn(name: str) -> bool:
    """True for a TabPFN generation whose weights run here, False for one behind an API."""
    return name.startswith("TabPFN") and name not in API_MODELS


def parse_list(value: str) -> list[str]:
    """Split a `MODELS=` value and return every name under its canonical spelling (rule 7)."""
    return [normalise(x.strip()) for x in value.split(",") if x.strip()]


def normalise(name: str) -> str:
    name = SYNONYMS.get(name, name)
    if name not in SUPPORTED:
        raise ValueError(f"unknown model {name!r}. Supported: {', '.join(SUPPORTED)}.")
    return name


def tabpfn_regressor(name: str, seed: int, n_est: int):
    """An unfitted TabPFNRegressor of generation `name`, seeded, with this repo's settings."""
    from importlib.metadata import version

    from tabpfn import TabPFNRegressor
    # CPU unless TABPFN_DEVICE says otherwise: every TabPFN row before 21.10.2026 ran on
    # CPU, and GPU kernels differ in the last bits.
    kw = dict(n_estimators=n_est, device=env.text("TABPFN_DEVICE", "cpu"),
              random_state=seed, ignore_pretraining_limits=True)
    if int(version("tabpfn").split(".")[0]) >= 9:
        kw["model_path"] = TABPFN_PATHS_9.get(name) or TABPFN_PATHS[name]
    elif name in TABPFN_PATHS_9 and name != "TabPFN-V3":
        raise RuntimeError(f"{name} needs tabpfn 9; this venv has {version('tabpfn')}")
    elif name in TABPFN_PATHS:
        kw["model_path"] = TABPFN_PATHS[name]
    if CATEGORICAL and CATEGORICAL_INDICES:
        kw["categorical_features_indices"] = list(CATEGORICAL_INDICES)
    if TABPFN_Y == "none":
        kw["inference_config"] = {"REGRESSION_Y_PREPROCESS_TRANSFORMS": (None,)}
    if TABPFN_PRECISION == "fp32":
        import torch
        kw["inference_precision"] = torch.float32
    return TabPFNRegressor(**kw)


def tabicl_regressor(seed: int, n_est: int, name: str = "TabICLv2"):
    """An unfitted TabICLRegressor, seeded; a fine-tuned arm loads its local checkpoint
    and never downloads another in its place."""
    from tabicl import TabICLRegressor
    kw = dict(n_estimators=n_est, device=TABICL_DEVICE, random_state=seed)
    if TABICL_PRECISION == "fp32":
        kw["use_amp"] = False
    if name in TABICL_FT:
        from common import paths
        path = paths.ROOT / TABICL_FT_DIR / f"{name}.ckpt"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; fine-tune the arm first")
        kw.update(model_path=str(path), allow_auto_download=False)
    return TabICLRegressor(**kw)


def lgbm_regressor(seed: int, **params):
    """An unfitted LGBMRegressor, seeded, at GBM's depth and learning rate and otherwise at
    the package defaults. `n_jobs=0` leaves the thread count to OMP_NUM_THREADS; the default
    takes every physical core. `deterministic` with a fixed histogram layout keeps a fit
    from depending on which layout happened to time faster."""
    from lightgbm import LGBMRegressor
    kw = dict(max_depth=3, learning_rate=0.1, random_state=seed, n_jobs=0, verbosity=-1,
              deterministic=True, force_col_wise=True)
    return LGBMRegressor(**{**kw, **params})


def tabpfn_quantiles(m, X, levels) -> np.ndarray:
    """(n, len(levels)) from a fitted TabPFNRegressor, which returns one array per level."""
    return np.stack([np.asarray(a, dtype=float) for a in
                     m.predict(X, output_type="quantiles", quantiles=list(levels))],
                    axis=1)


def quantiles(name: str, Xtr, ytr, Xte, seed: int, levels, n_est: int = 1) -> np.ndarray:
    """(n_test, len(levels)) predicted quantiles on the original target scale."""
    name = normalise(name)
    levels = list(levels)
    Xtr, Xte = np.asarray(Xtr, float), np.asarray(Xte, float)
    ytr = np.asarray(ytr, float)

    if name == "EXAONE":
        from common.adapters import exaone
        m = exaone.create(seed=seed, n_est=n_est)
        m.fit(Xtr, ytr)
        return np.asarray(exaone.quantiles(m, Xte, levels), dtype=float)

    if name in ("Causilo", "Causilo-1.5"):
        from common.adapters import causilo
        return causilo.quantiles(Xtr, ytr, Xte, seed, levels, n_est, name=name)

    if name == "LimiX-2":
        from common.adapters import limix
        return limix.quantiles(Xtr, ytr, Xte, seed, levels, n_est)

    if name == "Kumo-Tabular":
        from common.adapters import kumo
        return kumo.quantiles(Xtr, ytr, Xte, seed, levels, n_est)

    if name == "TabAbax":
        from common.adapters import tababax
        return tababax.quantiles(Xtr, ytr, Xte, seed, levels, n_est)

    if name == "Xiaomi-TabLDM":
        from common.adapters import tabldm
        return tabldm.quantiles(Xtr, ytr, Xte, seed, levels, n_est)

    if name == "TabDPT":
        # The bin head is read from one forward pass. Accepting n_est > 1 would put
        # that value in the CSV while a single member was measured.
        if n_est != 1:
            raise ValueError(f"TabDPT quantiles are read from one member; n_est={n_est}")
        from common.adapters import tabdpt
        return tabdpt.quantiles(Xtr, ytr, Xte, seed, levels)

    if name in NANOTABPFN:
        from common.adapters import nanotabpfn
        return nanotabpfn.quantiles(name, Xtr, ytr, Xte, seed, levels, n_est)

    if name == "TabICLv2" or name in TABICL_FT:
        m = tabicl_regressor(seed, n_est, name)
        m.fit(Xtr, ytr)
        return np.asarray(m.predict(Xte, output_type="quantiles", alphas=levels),
                          dtype=float)

    if name == "TabPFN-4":
        from common.adapters import tabpfn_api
        return tabpfn_api.quantiles(name, Xtr, ytr, Xte, seed, levels, n_est)

    if local_tabpfn(name):
        m = tabpfn_regressor(name, seed, n_est)
        m.fit(Xtr, ytr)
        return tabpfn_quantiles(m, Xte, levels)

    if name in tuned.NAMES:
        return tuned.quantiles(name, Xtr, ytr, Xte, seed, levels)

    if name == "XGB":
        import xgboost as xgb
        m = xgb.XGBRegressor(objective="reg:quantileerror",
                             quantile_alpha=np.array(levels),
                             n_estimators=300, max_depth=4, learning_rate=0.1,
                             random_state=seed, verbosity=0)
        m.fit(Xtr, ytr)
        q = np.asarray(m.predict(Xte), dtype=float)
        return q if q.ndim == 2 else q.reshape(len(Xte), -1)

    if name == "CB":
        # MultiQuantile fits every level in one model.
        from catboost import CatBoostRegressor
        alphas = ",".join(str(a) for a in levels)
        m = CatBoostRegressor(loss_function=f"MultiQuantile:alpha={alphas}",
                              iterations=500, depth=6, learning_rate=0.1,
                              random_seed=seed, verbose=False, allow_writing_files=False)
        m.fit(Xtr, ytr)
        q = np.asarray(m.predict(Xte), dtype=float)
        return q if q.ndim == 2 else q.reshape(len(Xte), -1)

    if name == "GBM":
        # random_state matters even with subsample=1.0: the splitter uses it to order
        # features and break ties.
        from sklearn.ensemble import GradientBoostingRegressor
        return np.column_stack([
            GradientBoostingRegressor(loss="quantile", alpha=a, n_estimators=200,
                                      max_depth=3, random_state=seed)
            .fit(Xtr, ytr).predict(Xte)
            for a in levels])

    if name == "LGBM":
        # One model per level, as GBM.
        return np.column_stack([
            lgbm_regressor(seed, objective="quantile", alpha=a, n_estimators=200)
            .fit(Xtr, ytr).predict(Xte)
            for a in levels]).astype(float)

    raise NotImplementedError(f"{name} has no quantile head; use mean() instead.")


def mean(name: str, Xtr, ytr, Xte, seed: int, n_est: int = 1) -> np.ndarray:
    """(n_test,) point prediction. For models with a quantile head, the median."""
    name = normalise(name)
    Xtr, Xte = np.asarray(Xtr, float), np.asarray(Xte, float)
    ytr = np.asarray(ytr, float)

    if name in tuned.NAMES:
        raise NotImplementedError(f"{name} is tuned for quantiles; its mean is not defined")

    if name == "TabFM":
        from common.adapters import tabfm
        return tabfm.mean(Xtr, ytr, Xte, seed, n_est)

    if name == "TabDPT":
        from common.adapters import tabdpt
        return tabdpt.mean(Xtr, ytr, Xte, seed, n_est)

    if name == "EXAONE":
        from common.adapters import exaone
        m = exaone.create(seed=seed, n_est=n_est)
        m.fit(Xtr, ytr)
        return np.asarray(m.predict(Xte), dtype=float)

    if name == "GBM":
        from sklearn.ensemble import GradientBoostingRegressor
        return np.asarray(
            GradientBoostingRegressor(n_estimators=300, max_depth=3,
                                      random_state=seed).fit(Xtr, ytr).predict(Xte),
            dtype=float)

    if name == "XGB":
        import xgboost as xgb
        m = xgb.XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.1,
                             random_state=seed, verbosity=0)
        m.fit(Xtr, ytr)
        return np.asarray(m.predict(Xte), dtype=float)

    if name == "CB":
        from catboost import CatBoostRegressor
        m = CatBoostRegressor(iterations=500, depth=6, learning_rate=0.1,
                              random_seed=seed, verbose=False, allow_writing_files=False)
        m.fit(Xtr, ytr)
        return np.asarray(m.predict(Xte), dtype=float)

    if name == "LGBM":
        m = lgbm_regressor(seed, n_estimators=300)
        m.fit(Xtr, ytr)
        return np.asarray(m.predict(Xte), dtype=float)

    return quantiles(name, Xtr, ytr, Xte, seed, [0.5], n_est)[:, 0]


def exceedance(name: str, Xtr, ytr, Xte, threshold: float, seed: int, n_est: int = 1,
               **laya) -> np.ndarray:
    """(n_test,) P(y > threshold) for every test row.

    A quantile head answers 1 - F(threshold), F interpolated over GRID, so the answer lies
    in [0.001, 0.999]. GBM is a classifier on the indicator, fitted to the context. Laya
    takes the rows as text, and its arm, question and sizes through `laya`; see
    common/adapters/laya.py.
    """
    name = normalise(name)
    ytr = np.asarray(ytr, float)

    if name == "Laya":
        from common.adapters import laya as _laya
        return _laya.exceedance(Xtr, ytr, Xte, threshold, seed=seed, **laya)

    if name == "GBM":
        from sklearn.ensemble import GradientBoostingClassifier
        m = GradientBoostingClassifier(n_estimators=200, max_depth=3, random_state=seed)
        m.fit(np.asarray(Xtr, float), (ytr > threshold).astype(int))
        return m.predict_proba(np.asarray(Xte, float))[:, 1]

    q = quantiles(name, Xtr, ytr, Xte, seed, GRID, n_est)
    # A crossing head would make F non-monotone, and np.interp needs it sorted.
    q = np.maximum.accumulate(q, axis=1)
    F = np.array([np.interp(threshold, row, GRID, left=GRID[0], right=GRID[-1])
                  for row in q])
    return 1.0 - F


def predictive_mean(name: str, Xtr, ytr, Xte, seed: int, n_est: int = 1) -> np.ndarray:
    """(n_test,) the model's own mean, where it publishes one.

    Unlike `mean`, TabICL and TabPFN are asked for `output_type="mean"` instead of the
    median. `mean` keeps the median because repair_mean and
    credibility were measured with it.
    """
    name = normalise(name)
    Xtr, Xte = np.asarray(Xtr, float), np.asarray(Xte, float)
    ytr = np.asarray(ytr, float)

    if name in ("Causilo", "Causilo-1.5"):
        from common.adapters import causilo
        return causilo.mean(Xtr, ytr, Xte, seed, n_est, name=name)
    if name == "LimiX-2":
        from common.adapters import limix
        return limix.mean(Xtr, ytr, Xte, seed, n_est)
    if name == "Kumo-Tabular":
        from common.adapters import kumo
        return kumo.mean(Xtr, ytr, Xte, seed, n_est)
    if name == "TabAbax":
        from common.adapters import tababax
        return tababax.mean(Xtr, ytr, Xte, seed, n_est)
    if name == "Xiaomi-TabLDM":
        from common.adapters import tabldm
        return tabldm.mean(Xtr, ytr, Xte, seed, n_est)
    if name == "TabICLv2" or name in TABICL_FT:
        m = tabicl_regressor(seed, n_est, name)
    elif local_tabpfn(name):
        m = tabpfn_regressor(name, seed, n_est)
    else:
        return mean(name, Xtr, ytr, Xte, seed, n_est)
    m.fit(Xtr, ytr)
    return np.asarray(m.predict(Xte, output_type="mean"), dtype=float)
