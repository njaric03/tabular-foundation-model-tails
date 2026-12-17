# -*- coding: utf-8 -*-
"""Xiaomi-TabLDM adapter (Xiaomi, September 2026): quantiles from its 999-level head.

Xiaomi-TabLDM (`xiaomi-research/xiaomi-tabldm`, package 0.1.0 at commit 13cc68eb, code and
weights Apache 2.0, weights public on the Hub as `occams/Xiaomi-TabLDM`) ships two model
lines. v2 is the package default and is the one measured here: `TabLDMv2Regressor`,
checkpoint `checkpoints/v2/reg_v2.ckpt`. Its official recipe (`tabldm/v2/_model/recipe.py`)
is the same in kind as Kumo-Tabular's:

- features are cast to float64, standardised, clipped to +-100 sds, sent through one of
  identity, power, robust scale with a saturating clip at +-3, or rank-Gaussian (round
  robin over members), and compressed beyond four sds with a log;
- the numerical target gets `Standardize()`, the plain mean and sd, then `FlipSign()`.
  Nothing caps or transforms it in the default setting;
- the 999 quantiles of each member are sorted, then averaged over members with
  `trim_fraction=0.2`, so one of eight members is dropped from each end and none of one.

The package also has an opt-in regression enhancement (`enhance="regression"`): half of
the members go through a Yeo-Johnson transform of the target and their quantile grids are
clamped to the 0.1% and 99.9% quantiles of the context target. It is off by default and
stays off here; it is the package's own form of the capping this thesis tests, so it is
worth one sentence in the text, not a separate arm.

The estimator exposes only the mean and the median, so the grid is read through
`_predict_table`, the method its own `predict` averages. The head predicts
tau_i = i / 1000 for i = 1..999; levels between are interpolated linearly and a level
outside [0.001, 0.999] raises, as for Kumo-Tabular.

TABLDM_DEVICE picks the device (default cpu, as every other model here). On CUDA the
package defaults to bfloat16 autocast, which a Turing card only emulates: on the RTX 2060
it moved Q(0.999) by up to 37% against the CPU for the same seed. TABLDM_AMP is therefore
`none` (float32) unless set, on every device; `auto` restores the package default. In
float32 the GPU stays within a median 2.5% of the CPU at Q(0.999). TABLDM_PATH may
name a local copy of the checkpoint; when empty the Hub cache is used, filled without a
login on the first fit.

    Q = tabldm.quantiles(Xtr, ytr, Xte, seed=7000, levels=[0.5, 0.99])
"""
from __future__ import annotations

import numpy as np

from common import env

NATIVE = np.arange(1, 1000) / 1000


def create(seed: int, n_est: int = 1):
    """An unfitted TabLDMv2Regressor with the official recipe, seeded."""
    from tabldm import TabLDMv2Regressor
    amp = env.text("TABLDM_AMP", "none")
    return TabLDMv2Regressor(model_path=env.text("TABLDM_PATH", "") or None,
                             n_estimators=int(n_est), random_state=int(seed),
                             device=env.text("TABLDM_DEVICE", "cpu"),
                             amp_dtype=None if amp == "none" else amp)


def native(Xtr, ytr, Xte, seed, n_est=1) -> np.ndarray:
    """(n_test, 999) the head's quantiles after the package's own ensemble average."""
    m = create(seed, n_est)
    m.fit(np.asarray(Xtr, float), np.asarray(ytr, float))
    q = np.asarray(m._predict_table(np.asarray(Xte, float)), dtype=float)
    if q.shape != (len(Xte), len(NATIVE)):
        raise RuntimeError(f"Xiaomi-TabLDM returned {q.shape}, expected "
                           f"({len(Xte)}, {len(NATIVE)})")
    return q


def quantiles(Xtr, ytr, Xte, seed, levels, n_est=1) -> np.ndarray:
    """(n_test, len(levels)) on the original target scale."""
    levels = np.asarray(list(levels), float)
    if levels.min() < NATIVE[0] - 1e-12 or levels.max() > NATIVE[-1] + 1e-12:
        raise ValueError(f"Xiaomi-TabLDM publishes levels {NATIVE[0]} to {NATIVE[-1]} "
                         f"only; asked for {levels.min()} to {levels.max()}")
    q = native(Xtr, ytr, Xte, seed, n_est)
    return np.stack([np.interp(levels, NATIVE, row) for row in q])


def mean(Xtr, ytr, Xte, seed, n_est=1) -> np.ndarray:
    """(n_test,) the average of the 999 quantiles, the package's own `predict`."""
    return native(Xtr, ytr, Xte, seed, n_est).mean(axis=1)
