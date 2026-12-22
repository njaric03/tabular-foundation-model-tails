# -*- coding: utf-8 -*-
"""TabICLv2 with a power transform of the target in half of its members.

The default ensemble of TabPFN fits a Yeo-Johnson transform of the target in every other
member; TabICLv2 gives every member the same standardised target. `quantiles` keeps
TabICLv2's own views of the features and changes the target only: within each feature
normalisation every second member is fitted on the transform TabPFN calls "safepower",
applied to the standardised target, and its quantiles are mapped back before the members
are averaged, as `TabICLRegressor.predict` averages them.

A transform with a negative exponent has a finite supremum, so a predicted quantile can
lie outside its range. TabPFN cancels the bins whose borders come back non-finite or
beyond 1000 sd; here such a value is left out of the average. `LAST["broken"]` holds the
share of the transformed members' values left out by the last call.
"""
from __future__ import annotations

import warnings

import numpy as np

LIMIT = 1e3
LAST = {"broken": 0.0, "transformed": 0, "members": 0}


def power_transform():
    """The target transform of TabPFN's default ensemble, unfitted."""
    from tabpfn.preprocessing.steps.reshape_feature_distribution_step import (
        get_all_reshape_feature_distribution_preprocessors,
    )
    return get_all_reshape_feature_distribution_preprocessors(num_examples=0)["safepower"]


def average(outputs, transform):
    """Mean over members of (quantiles, is_transformed) pairs on the standardised scale."""
    maps = []
    broken = total = 0
    for q, transformed in outputs:
        q = np.asarray(q, dtype=float)
        if transformed:
            # A value beyond the supremum warns in log1p and comes back NaN, counted below.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                z = transform.inverse_transform(q.reshape(-1, 1)).reshape(q.shape)
            bad = ~np.isfinite(z) | (np.abs(z) > LIMIT)
            broken += int(bad.sum())
            total += bad.size
            q = np.where(bad, np.nan, z)
        maps.append(q)
    LAST.update(broken=broken / total if total else 0.0, members=len(maps),
                transformed=sum(t for _, t in outputs))
    with warnings.catch_warnings():
        warnings.simplefilter("error", category=RuntimeWarning)
        return np.nanmean(np.stack(maps), axis=0)


def quantiles(m, X, levels) -> np.ndarray:
    """(n, len(levels)) from a fitted TabICLRegressor, half its members transformed."""
    transform = power_transform()
    transform.fit(np.asarray(m.ensemble_generator_.y_, dtype=float).reshape(-1, 1))
    outputs = []
    views = m.ensemble_generator_.transform(m.X_encoder_.transform(X), mode="both")
    for Xs, ys in views.values():
        ys = np.array(ys, dtype=float)
        on = np.arange(len(ys)) % 2 == 1
        for i in np.flatnonzero(on):
            ys[i] = transform.transform(ys[i].reshape(-1, 1)).ravel()
        out = m._batch_forward(Xs, ys, output_type=["quantiles"], alphas=list(levels))
        outputs += list(zip(out, on))
    z = average(outputs, transform)
    return m.y_scaler_.inverse_transform(z.reshape(-1, 1)).reshape(z.shape)
