# -*- coding: utf-8 -*-
"""TabICLv2 on a context whose standardised targets are given by the caller.

`TabICLRegressor` standardises the context targets by their mean and sd, runs every
member on that one vector and maps the averaged quantiles back. `standardised` keeps the
model's own views of the features and replaces the vector, so the response to a
standardised context can be measured for contexts the library never builds itself: the
clean targets compressed as an added extreme value compresses them, without that row, or
the row without the compression. The output stays on the standardised scale.
"""
from __future__ import annotations

import numpy as np


def standardised(X, z, X_test, seed, levels, n_est=1, device="cpu") -> np.ndarray:
    """(n_test, len(levels)) quantiles on the standardised scale for the context (X, z)."""
    from tabicl import TabICLRegressor
    z = np.asarray(z, dtype=float)
    m = TabICLRegressor(n_estimators=n_est, device=device, random_state=seed)
    m.fit(X, z)
    own = np.asarray(m.ensemble_generator_.y_, dtype=float)
    outputs = []
    views = m.ensemble_generator_.transform(m.X_encoder_.transform(X_test), mode="both")
    for Xs, ys in views.values():
        ys = np.array(ys, dtype=float)
        if not all(np.array_equal(row, own) for row in ys):
            raise ValueError("a member's context targets are not in the order of the input")
        ys[:] = z
        outputs += list(m._batch_forward(Xs, ys, output_type=["quantiles"],
                                         alphas=list(levels)))
    return np.mean(np.stack(outputs), axis=0)
