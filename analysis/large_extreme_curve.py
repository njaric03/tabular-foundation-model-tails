# -*- coding: utf-8 -*-
"""Verdicts of rules C1 to C4 of 24.12.2026 and the figure of the whole response curve.

Reads `large_extreme_curve_tabicl.csv` of `run/large_extreme_curve.sh`. The rules were
written with this script, before the run; the figure was drawn after it.

    python -m analysis.large_extreme_curve
"""
import numpy as np
import pandas as pd

from analysis.confirm_ensemble_log import verdict as say
from common import paths, tables

NAME = "large_extreme_curve_tabicl.csv"
# The same rules on other configurations, by the sections that follow the first.
OTHERS = ["large_extreme_curve_tabicl_nest8.csv"]
TABDPT = "large_extreme_curve_tabdpt.csv"
TABPFN = ["TabPFN-V3", "TabPFN-v3.5"]
FLAT = 0.05          # changes of the median curve below this many clean sd are not a turn
NEED = 8
TAGS = ["q50", "q90", "q99", "q999"]
LABELS = ["0,5", "0,9", "0,99", "0,999"]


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


def rules(d, judged=("C1", "C2", "C3", "C4"), prefix=""):
    def verdict(rule, ok, detail):
        if rule in judged:
            say(prefix + rule, ok, detail)
        else:
            print(f"{rule:4s} --     {detail}")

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


def law(d, tags=("q99", "q999")):
    """D1 and D2: the slope and the level at a shift of 20000, at the given levels."""
    far = d[d.dose == 20000]
    band = lambda stat: ((far[[f"{stat}_{t}" for t in tags]] >= 0.9)
                         & (far[[f"{stat}_{t}" for t in tags]] <= 1.1)).all(axis=1)
    gap = float(d[[f"gap_{t}" for t in TAGS]].max().max())
    say("D0", gap <= 1e-3, f"largest gap in units of the mean target {gap:.1e}")
    for rule, ok in (("D1", band("slope") & (far[[f"corr_{t}" for t in tags]] >= 0.99)
                      .all(axis=1)), ("D2", band("ratio"))):
        by = ok.groupby(far.xi).agg(["sum", "size"])
        say(rule, bool((by["sum"] >= 9).all()),
            ", ".join(f"xi {xi}: {int(r['sum'])} of {int(r['size'])}"
                      for xi, r in by.iterrows()))
    cols = [f"{s}_{t}" for s in ("slope", "ratio", "corr", "d") for t in TAGS]
    print(far[cols].agg(["min", "median", "max"]).T.round(6).to_string())


def figure(d, name="large_extreme_curve.png"):
    """The response in clean sd against the sd shift, one panel per xi: the measured
    quantiles, their clean values and the lines of the large-extreme law."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"],
                         "mathtext.fontset": "stix", "savefig.facecolor": "white"})
    colours = dict(zip(TAGS, ["#4d4d4d", "#2c7fb8", "#d95f0e", "#7a0177"]))
    fig, axes = plt.subplots(1, d.xi.nunique(), figsize=(9.6, 4.3), sharey=True)
    for ax, (xi, g) in zip(np.atleast_1d(axes), d.groupby("xi")):
        for t, label in zip(TAGS, LABELS):
            v = g.assign(q=(g[f"q_{t}"] - g.ybar) / g.sd,
                         line=(g.y0 - g.ybar) * g[f"d_{t}"] / g.sd,
                         clean=(g[f"clean_{t}"] - g.ybar) / g.sd)
            m = v.groupby("dose")[["q", "line", "clean"]].median()
            lo, hi = (v.groupby("dose").q.quantile(p) for p in (0.25, 0.75))
            ax.fill_between(m.index, lo, hi, color=colours[t], alpha=.15, lw=0)
            ax.plot(m.index, m.q, color=colours[t], marker="o", ms=3.2, lw=1.4, label=label)
            ax.plot(m.index, m.line, color=colours[t], ls="--", lw=.9)
            ax.plot([1, m.index.min()], [m.clean.iloc[0]] * 2, color=colours[t], lw=2.4,
                    solid_capstyle="butt")
        ax.set_xscale("log")
        ax.set_yscale("symlog", linthresh=1.0)
        ax.set_xlim(1, 3e4)
        ax.axhline(0, color="black", lw=.5)
        for k in (4, 50):
            ax.axvline(k, color="grey", lw=.6, ls=":")
        ax.set_title(f"ξ = {str(xi).replace('.', ',')}", fontsize=11)
        ax.grid(alpha=.25, lw=.4)
    axes[0].set_ylabel("predviđeni kvantil manje sredina konteksta,\n"
                       "u standardnim devijacijama ispravnog konteksta", fontsize=10)
    axes[0].legend(title="nivo kvantila", fontsize=9, title_fontsize=9, loc="upper left")
    fig.supxlabel("pomeraj standardne devijacije koji izaziva dodati red\n"
                  "pune linije: izmereno (medijana i kvartili preko 10 ponavljanja); "
                  "isprekidane: zakon velikog ekstrema;\ndebele crte levo: kontekst bez "
                  "dodatog reda; tačkasto: pomeraji 4 i 50", fontsize=9.5)
    fig.tight_layout()
    out = paths.ROOT / "figures" / name
    fig.savefig(out, dpi=180, bbox_inches="tight", pad_inches=.07)
    print(f"figure -> {out}")


def main():
    for name in (NAME, *OTHERS):
        path = paths.result(f"h2_leverage/{name}")
        if not path.exists():
            print(f"{name}: not there yet")
            continue
        print(f"\n{name}")
        d = tables.ok_rows(pd.read_csv(path))
        rules(d)
        if name == NAME:
            figure(d)
    for m in TABPFN:
        for n, judged in ((1, ("C1", "C4")), (8, ())):
            name = f"large_extreme_curve_{m}_nest{n}.csv"
            path = paths.result(f"h2_leverage/{name}")
            if not path.exists():
                print(f"{name}: not there yet")
                continue
            print(f"\n{name}")
            rules(tables.ok_rows(pd.read_csv(path)), judged=judged, prefix="PC ")
    path = paths.result(f"h2_leverage/{TABDPT}")
    if path.exists():
        print(f"\n{TABDPT}")
        d = tables.ok_rows(pd.read_csv(path))
        law(d)
        figure(d, "large_extreme_curve_tabdpt.png")
        rules(d, judged=("C1", "C4"), prefix="D3 ")
    else:
        print(f"{TABDPT}: not there yet")


if __name__ == "__main__":
    main()
