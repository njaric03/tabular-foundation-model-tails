# -*- coding: utf-8 -*-
"""Verdicts of rules C1 to C4 of 24.12.2026 and the figure of the whole response curve.

Reads `large_extreme_curve_tabicl.csv` of `run/large_extreme_curve.sh`. The rules were
written with this script, before the run; the figure was drawn after it.

    python -m analysis.large_extreme_curve
"""
import numpy as np
import pandas as pd

from analysis.confirm_ensemble_log import verdict
from common import paths, tables

NAME = "large_extreme_curve_tabicl.csv"
FLAT = 0.05          # changes of the median curve below this many clean sd are not a turn
NEED = 8


def curve(d, col):
    """Median over seeds by shift, one column per xi."""
    return d.pivot_table(index="dose", columns="xi", values=col, aggfunc="median")


def turns(values):
    """Signs of the successive changes of a curve, flat steps dropped, repeats merged."""
    signs = [int(np.sign(v)) for v in np.diff(values) if abs(v) >= FLAT]
    return [s for i, s in enumerate(signs) if i == 0 or s != signs[i - 1]]


def predicted_return(r):
    """The shift at which ybar + (M - ybar) D reaches the clean Q(0.99)."""
    n = r.n_train
    d = (r.clean_q99 - r.ybar) / r.d_q99 / r.sd
    return float(np.sqrt(n / (n + 1) + n * d ** 2 / (n + 1) ** 2))


def measured_return(g):
    """The shift at which delta_q99 crosses zero from below for the last time, by linear
    interpolation between neighbouring shifts; NaN when it does not."""
    g = g.sort_values("dose")
    x, y = g.dose.to_numpy(), g.delta_q99.to_numpy()
    up = [i for i in range(len(x) - 1) if y[i] < 0 <= y[i + 1]]
    if not up:
        return np.nan
    i = up[-1]
    return float(x[i] - y[i] * (x[i + 1] - x[i]) / (y[i + 1] - y[i]))


def rules(d):
    c = curve(d, "delta_q99")
    print("delta of Q(0.99) in clean sd, median over seeds:")
    print(c.round(3).to_string())
    ok, text = True, []
    for xi in c.columns:
        v = c[xi].dropna()
        low = float(v.idxmin())
        ok &= turns(v.to_numpy()) == [-1, 1] and 200 <= low <= 2000
        text.append(f"xi {xi}: turns {turns(v.to_numpy())}, minimum at {low:g}")
    verdict("C1", ok, "; ".join(text))

    c = curve(d, "rest_q999")
    print("rest of Q(0.999) in clean sd, median over seeds:")
    print(c.round(3).to_string())
    ok, text = True, []
    for xi in c.columns:
        v = c[xi].dropna()
        peak, far = float(v.idxmax()), float(v[v.index >= 5000].abs().max())
        ok &= 20 <= peak <= 500 and far <= 1
        text.append(f"xi {xi}: peak at {peak:g}, largest |rest| from 5000 on {far:.2f}")
    verdict("C2", ok, "; ".join(text))

    far = d[d.dose >= 5000]
    worst = max(float(curve(far, f"rest_{t}").abs().max().max()) for t in ("q50", "q90", "q99"))
    verdict("C3", worst <= 0.2, f"largest |rest| at 0.5, 0.9 and 0.99 from 5000 on: {worst:.3f}")

    one = d.drop_duplicates(["xi", "seed"]).set_index(["xi", "seed"])
    pred = one.apply(predicted_return, axis=1)
    seen = d.groupby(["xi", "seed"]).apply(measured_return, include_groups=False)
    ratio = (seen / pred).rename("ratio")
    good = ((ratio >= 1 / 1.3) & (ratio <= 1.3)).groupby("xi").agg(["sum", "size"])
    verdict("C4", bool((good["sum"] >= NEED).all()),
            ", ".join(f"xi {xi}: {int(r['sum'])} of {int(r['size'])}"
                      for xi, r in good.iterrows()))
    print(f"     measured over predicted return shift, median {ratio.median():.3f}, "
          f"from {ratio.min():.3f} to {ratio.max():.3f}; predicted median {pred.median():.0f}")


def main():
    path = paths.result(f"h2_leverage/{NAME}")
    if not path.exists():
        print(f"{NAME}: not there yet")
        return
    rules(tables.ok_rows(pd.read_csv(path)))


if __name__ == "__main__":
    main()
