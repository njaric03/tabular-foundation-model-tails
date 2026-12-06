# -*- coding: utf-8 -*-
"""TabAbax adapter (Bairong, October 2026): a TabICLv2 derivative with a new prior.

TabAbax (`tababax-research/TabAbax`, code BSD-3-Clause where it is TabICL's, weights
`tababax-ai/TabAbax` under CC-BY-NC-4.0) keeps TabICLv2's in-context transformer and its
scikit-learn surface, and changes the feature embedding and the synthetic prior. The
regressor is TabICL's: features get the `outlier_threshold=4.0` z-score clip, the target a
plain sklearn `StandardScaler` (`_sklearn/regressor.py`, `fit`), and the quantiles of the
members are averaged after the inverse transform, untrimmed. Nothing caps the target.
That makes it the pair to TabICLv2 here: the same head and target path, another prior.

Two defaults are overridden. `context_subsample="auto"` samples context rows when the
planner thinks one activation would not fit the machine (`_sklearn/base.py`), so the
leverage row could be dropped on a small GPU and kept on a large one; it is off here, and a
table that does not fit fails instead. `device` would pick CUDA when present; CPU is named
unless TABABAX_DEVICE says otherwise, as for every other model. TABABAX_REVISION pins the
checkpoint commit on the Hub (unset follows the default branch, which the authors say can
be republished in place).

    Q = tababax.quantiles(Xtr, ytr, Xte, seed=7000, levels=[0.5, 0.99])
"""
from __future__ import annotations

import numpy as np

from common import env


def create(seed: int, n_est: int = 1):
    """An unfitted TabAbaxRegressor, seeded."""
    from tababax import TabAbaxRegressor
    revision = env.text("TABABAX_REVISION", "") or None
    return TabAbaxRegressor(n_estimators=n_est, random_state=seed,
                            device=env.text("TABABAX_DEVICE", "cpu"),
                            context_subsample=False, checkpoint_revision=revision)


def quantiles(Xtr, ytr, Xte, seed, levels, n_est=1) -> np.ndarray:
    """(n_test, len(levels)) on the original target scale."""
    m = create(seed, n_est)
    m.fit(np.asarray(Xtr, float), np.asarray(ytr, float))
    return np.asarray(m.predict(np.asarray(Xte, float), output_type="quantiles",
                                alphas=list(levels)), dtype=float)


def mean(Xtr, ytr, Xte, seed, n_est=1) -> np.ndarray:
    """(n_test,) the package's own mean."""
    m = create(seed, n_est)
    m.fit(np.asarray(Xtr, float), np.asarray(ytr, float))
    return np.asarray(m.predict(np.asarray(Xte, float), output_type="mean"), dtype=float)
