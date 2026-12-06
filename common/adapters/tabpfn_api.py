# -*- coding: utf-8 -*-
"""TabPFN-4 adapter (Prior Labs, announced 19.11.2026): quantiles through Prior Labs' API.

TabPFN-4 is served only by Prior Labs' API, as `v4_default` in `tabpfn-client`; its
weights are not released. Context and test rows are sent to their servers, so only
synthetic and public tables go through it. The API token comes from tabpfn-client's own
login (`tabpfn_client.init()`) and is never read here. The server's preprocessing cannot
be checked, so a result is a dated black-box measurement of the hosted model.

    Q = tabpfn_api.quantiles("TabPFN-4", Xtr, ytr, Xte, seed=7000, levels=[0.5, 0.99])
"""
from __future__ import annotations

import numpy as np

MODEL_PATHS = {"TabPFN-4": "v4_default"}


def create(name: str, seed: int, n_est: int = 1):
    """An unfitted tabpfn_client.TabPFNRegressor for the hosted model `name`, seeded."""
    from tabpfn_client import TabPFNRegressor
    return TabPFNRegressor(model_path=MODEL_PATHS[name], n_estimators=int(n_est),
                           random_state=int(seed), ignore_pretraining_limits=True)


def quantiles(name: str, Xtr, ytr, Xte, seed, levels, n_est=1) -> np.ndarray:
    """(n_test, len(levels)) on the original target scale."""
    m = create(name, seed, n_est)
    m.fit(np.asarray(Xtr, float), np.asarray(ytr, float))
    out = m.predict(np.asarray(Xte, float), output_type="quantiles",
                    quantiles=[float(a) for a in levels])
    return np.stack([np.asarray(a, float) for a in out], axis=1)
