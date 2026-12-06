# -*- coding: utf-8 -*-
"""Kumo-Tabular adapter (NVIDIA, September 2026): quantiles from its 999-level head.

Kumo-Tabular lives in NVIDIA's `structured-data-models` package (`sdm`, Apache 2.0, weights
under OpenMDW 1.1, `nvidia/Kumo-Tabular` revision v1.0.1). Its default recipe
(`sdm/models/kumo/tabular/recipe.py`, package 0.3.0) treats features and target apart:

- features are cast to float64, standardised, clipped to +-100 sds, sent through one of
  identity, power, robust scale with a saturating clip at +-3, or rank-Gaussian (round
  robin over members), and compressed beyond four sds with a log;
- the numerical target gets `Standardize()`, the plain mean and sd, then `FlipSign()`,
  which negates it with probability 0.5 per member. Nothing caps or transforms it;
- the 999 quantiles of each member are sorted, then averaged over members with
  `trim_fraction=0.2`: `int(0.2 * E)` members are dropped from each end of every
  quantile, one of eight by default and none of one.

The head predicts tau_i = i / 1000 for i = 1..999 on the original target scale. Levels
between are interpolated linearly; a level outside [0.001, 0.999] raises, because the
package publishes no tail beyond its outermost quantile. 0.999 is the last native level.

The model takes float32 tensors, as `TableTensor.from_pandas` would hand it; float64 inputs
fail in its first linear layer. KUMO_SIZE picks the checkpoint (default `large`, 216M
parameters) and KUMO_DEVICE the device (default cpu, as every other model here).

    Q = kumo.quantiles(Xtr, ytr, Xte, seed=7000, levels=[0.5, 0.99])
"""
from __future__ import annotations

import numpy as np

from common import env

NATIVE = np.arange(1, 1000) / 1000

_models: dict = {}


def load():
    """One model per size and device, loaded on the first call and reused after it.

    `fit` clears the cached context, so reusing the weights across fits is safe.
    """
    size = env.text("KUMO_SIZE", "large")
    device = env.text("KUMO_DEVICE", "cpu")
    key = (size, device)
    if key not in _models:
        from sdm.models import KumoTabular
        m = KumoTabular(task="regression", size=size, device=device)
        m.eval()
        _models[key] = m
    return _models[key]


def native(Xtr, ytr, Xte, seed, n_est=1) -> np.ndarray:
    """(n_test, 999) the head's quantiles after the package's own ensemble average."""
    import torch
    m = load()
    device = env.text("KUMO_DEVICE", "cpu")
    f32 = dict(dtype=torch.float32, device=device)
    X = torch.as_tensor(np.asarray(Xtr, float), **f32)
    y = torch.as_tensor(np.asarray(ytr, float), **f32).reshape(-1, 1)
    Xq = torch.as_tensor(np.asarray(Xte, float), **f32)
    # The generator draws the sign flips, the feature transform cycle and the column
    # shuffle; seeding it is this model's random_state (rule 4).
    g = torch.Generator(device=device).manual_seed(int(seed))
    m.fit(X, y, num_estimators=int(n_est), generator=g)
    out = m.predict(Xq)
    q = out.to_pandas().to_numpy(dtype=float)
    if q.shape != (len(Xq), len(NATIVE)):
        raise RuntimeError(f"Kumo-Tabular returned {q.shape}, expected "
                           f"({len(Xq)}, {len(NATIVE)})")
    return q


def quantiles(Xtr, ytr, Xte, seed, levels, n_est=1) -> np.ndarray:
    """(n_test, len(levels)) on the original target scale."""
    levels = np.asarray(list(levels), float)
    if levels.min() < NATIVE[0] - 1e-12 or levels.max() > NATIVE[-1] + 1e-12:
        raise ValueError(f"Kumo-Tabular publishes levels {NATIVE[0]} to {NATIVE[-1]} "
                         f"only; asked for {levels.min()} to {levels.max()}")
    q = native(Xtr, ytr, Xte, seed, n_est)
    return np.stack([np.interp(levels, NATIVE, row) for row in q])


def mean(Xtr, ytr, Xte, seed, n_est=1) -> np.ndarray:
    """(n_test,) the average of the 999 quantiles, the mean the package's head implies."""
    return native(Xtr, ytr, Xte, seed, n_est).mean(axis=1)
