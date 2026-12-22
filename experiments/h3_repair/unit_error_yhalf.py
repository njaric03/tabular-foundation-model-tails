# -*- coding: utf-8 -*-
"""`unit_error_confirm.py` for TabICLv2 with a power transform of the target in half of its
members, the counterpart of TabPFN's default ensemble (22.12.2026).

The draws, rows and losses are those of `unit_error_confirm.py`, raw arm; only the way
TabICLv2 fits its members changes, see `common/adapters/tabicl_y.py`. Two columns are
added: `y_transforms` is `half` in every row, `yj_broken` is the share of the transformed
members' values outside the range of the inverse. Predictions Z1 and Z2 in
docs/predictions_2212.md, verdicts from `analysis/nest8_2212.py`.

    sh run/nest8_2212.sh y_half AutoClaims
"""
import types

from common import append, models
from common.adapters import tabicl_y
from experiments.h3_repair import unit_error_confirm as confirm

EXTRA = ["y_transforms", "yj_broken"]


def quantiles(name, Xtr, ytr, Xte, seed, levels, n_est=1):
    if models.normalise(name) != "TabICLv2":
        raise ValueError(f"{name}: only TabICLv2 has the half transform")
    m = models.tabicl_regressor(seed, n_est)
    m.fit(Xtr, ytr)
    return tabicl_y.quantiles(m, Xte, levels)


def write(output, row, columns):
    # The clean raw row reuses the reference fit, the last one before it is written.
    broken = "" if row["reason"] else tabicl_y.LAST["broken"]
    append.write(output, dict(row, y_transforms="half", yj_broken=broken), columns)


def main():
    if confirm.ARM_NAMES != ["raw"]:
        raise ValueError("measured for ARMS=raw only")
    confirm.COLUMNS = confirm.COLUMNS + EXTRA
    confirm.models = types.SimpleNamespace(**{**vars(models), "quantiles": quantiles})
    confirm.append = types.SimpleNamespace(done=append.done, key=append.key, write=write)
    confirm.main()


if __name__ == "__main__":
    main()
